"""
==============================================================
DECODER.PY — Décodeur de Reconstruction + Neutralisation du Style
==============================================================
Deux composants :

1. SemanticDecoder
   Reconstruit la phrase depuis [z_s, z_t]
   L_rec = CrossEntropy(decoder([z_s, z_t]), x)
   → Garantit que z_s + z_t préservent toute l'information

2. StyleNeutralizer
   Remplace z_t par z_neutral (vecteur moyen des phrases non-toxiques)
   z_t_detox = (1 - alpha) * z_t + alpha * z_neutral
   → Interpolation pour retirer graduellement la toxicité

Le décodeur utilise un Transformer autorégressif léger
(ou peut être remplacé par T5/BART pour de meilleures performances).
==============================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


LATENT_DIM  = 256
VOCAB_SIZE  = 30522   # Vocabulaire bert-base-uncased
MAX_LEN     = 256


class SemanticDecoder(nn.Module):
    """
    Décodeur qui reconstruit la séquence de tokens depuis [z_s, z_t].

    Architecture :
      [z_s ; z_t] (2 * latent_dim) → projection → Transformer Decoder
      → logits sur le vocabulaire (vocab_size)

    Loss associée (L_rec) :
      CrossEntropy entre les tokens prédits et les tokens originaux.
      Cette loss force le modèle à préserver toute l'information
      dans la paire (z_s, z_t).

    Pourquoi reconstruire depuis [z_s, z_t] ensemble ?
      Si on reconstruisait depuis z_s seul, le modèle pourrait
      "tricher" en encodant la toxicité dans z_s.
      La reconstruction conjointe garantit que z_s + z_t suffisent
      à reproduire l'entrée, sans que l'un n'empiète sur l'autre.
    """

    def __init__(
        self,
        latent_dim:  int = LATENT_DIM,
        vocab_size:  int = VOCAB_SIZE,
        hidden_dim:  int = 512,
        num_layers:  int = 2,
        num_heads:   int = 8,
        dropout:     float = 0.1,
        max_len:     int = MAX_LEN,
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.max_len    = max_len

        # Projection [z_s ; z_t] → hidden_dim
        # Concatène les deux vecteurs latents avant le décodage
        self.latent_proj = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # Embeddings de position pour le décodeur
        self.pos_embedding = nn.Embedding(max_len, hidden_dim)

        # Embeddings de tokens pour le décodeur
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)

        # Couches Transformer du décodeur
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,   # (B, L, D) au lieu de (L, B, D)
            norm_first=True,    # Pre-LN pour une meilleure stabilité
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_layers
        )

        # Tête de prédiction → vocabulaire
        self.output_proj = nn.Linear(hidden_dim, vocab_size)

        # Partage des poids entre embedding et projection de sortie
        # (technique standard pour améliorer la généralisation)
        self.output_proj.weight = self.token_embedding.weight

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.latent_proj[0].weight)
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.pos_embedding.weight,   std=0.02)

    def forward(
        self,
        z_s:        torch.Tensor,           # (B, latent_dim)
        z_t:        torch.Tensor,           # (B, latent_dim)
        tgt_ids:    torch.Tensor,           # (B, L) tokens cibles (décalés)
        tgt_mask:   Optional[torch.Tensor] = None,   # masque causal
    ) -> torch.Tensor:
        """
        Passe avant du décodeur.

        Paramètres :
            z_s     : vecteur sémantique
            z_t     : vecteur de style (ou z_t_detox pour la génération)
            tgt_ids : tokens cibles décalés d'une position (teacher forcing)
            tgt_mask: masque causal autorégressif

        Retourne :
            logits : (B, L, vocab_size) — scores sur le vocabulaire
        """
        B, L = tgt_ids.shape
        device = z_s.device

        # Concaténation et projection des vecteurs latents
        z = torch.cat([z_s, z_t], dim=-1)          # (B, 2*latent_dim)
        memory = self.latent_proj(z).unsqueeze(1)   # (B, 1, hidden_dim)
        # Note : memory = 1 seul vecteur "mémoire" pour le décodeur

        # Embeddings des tokens cibles + position
        positions = torch.arange(L, device=device).unsqueeze(0)  # (1, L)
        tgt_emb   = (
            self.token_embedding(tgt_ids) +
            self.pos_embedding(positions)
        )   # (B, L, hidden_dim)

        # Masque causal : empêche chaque token de voir le futur
        if tgt_mask is None:
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(
                L, device=device
            )

        # Décodage autorégressif
        decoded = self.transformer_decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=tgt_mask,
        )   # (B, L, hidden_dim)

        # Projection vers le vocabulaire
        logits = self.output_proj(decoded)   # (B, L, vocab_size)
        return logits

    def reconstruction_loss(
        self,
        logits:    torch.Tensor,   # (B, L, vocab_size)
        target:    torch.Tensor,   # (B, L) tokens originaux
        pad_token: int = 0,
    ) -> torch.Tensor:
        """
        L_rec = CrossEntropy(logits, target)

        Ignore les tokens de padding (pad_token=0) dans le calcul.
        """
        B, L, V = logits.shape
        return F.cross_entropy(
            logits.reshape(B * L, V),
            target.reshape(B * L),
            ignore_index=pad_token,
        )


class StyleNeutralizer(nn.Module):
    """
    Module de neutralisation du style toxique.

    Remplace z_t par un vecteur neutre appris depuis les
    phrases non-toxiques du corpus.

    Deux stratégies :
      1. Remplacement total  : z_t_detox = z_neutral
      2. Interpolation       : z_t_detox = (1-alpha)*z_t + alpha*z_neutral
         alpha=0 → texte original | alpha=1 → totalement neutralisé

    Le vecteur z_neutral est la MOYENNE des z_t des phrases
    non-toxiques calculée pendant l'entraînement.
    """

    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.latent_dim = latent_dim

        # Vecteur neutre appris (initialisé à zéro, mis à jour pendant l'entraînement)
        self.z_neutral = nn.Parameter(
            torch.zeros(latent_dim), requires_grad=True
        )

    def update_neutral_vector(self, z_t_batch: torch.Tensor, is_toxic: torch.Tensor):
        """
        Met à jour z_neutral avec la moyenne des z_t non-toxiques.

        Appelé pendant l'entraînement avec un momentum exponentiel
        pour une mise à jour stable.

        Paramètres :
            z_t_batch : (B, latent_dim) — vecteurs de style du batch
            is_toxic  : (B,) — masque booléen (True si toxique)
        """
        non_toxic_mask = ~is_toxic.bool()
        if non_toxic_mask.sum() > 0:
            z_t_neutral = z_t_batch[non_toxic_mask].detach().mean(dim=0)
            # Mise à jour avec momentum (EMA : Exponential Moving Average)
            with torch.no_grad():
                self.z_neutral.data = (
                    0.99 * self.z_neutral.data + 0.01 * z_t_neutral
                )

    def neutralize(
        self,
        z_t:   torch.Tensor,   # (B, latent_dim)
        alpha: float = 1.0,    # 0=original, 1=totalement neutralisé
    ) -> torch.Tensor:
        """
        Neutralise le vecteur de style par interpolation.

        z_t_detox = (1 - alpha) * z_t + alpha * z_neutral

        Retourne z_t_detox de même shape que z_t.
        """
        z_neutral = self.z_neutral.unsqueeze(0).expand_as(z_t)
        return (1.0 - alpha) * z_t + alpha * z_neutral

    def forward(self, z_t: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        """Alias de neutralize() pour l'API PyTorch standard."""
        return self.neutralize(z_t, alpha)
