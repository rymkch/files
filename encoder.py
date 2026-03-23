"""
==============================================================
ENCODER.PY — Encodeur BERT avec Disentanglement Sémantique/Style
==============================================================
Implémente l'encodeur décrit dans l'architecture :

  H = BertEncoder(TokenEmbedding + PositionalEmbedding)
  h = h_cls   ← représentation [CLS] (768 dim)

  Décomposition en deux vecteurs latents :
    z_s = W_s · h + b_s   → représentation SÉMANTIQUE
    z_t = W_t · h + b_t   → représentation STYLE TOXIQUE

  Deux têtes spécialisées :
    - Semantic Head  : z_s ne doit PAS encoder la toxicité
    - Style Head     : z_t encode l'intensité/style toxique

Architecture complète :
  [Texte] → BERT → h_cls → [z_s | z_t]
                              ↓       ↓
                         Sémantique  Toxicité
==============================================================
"""

import torch
import torch.nn as nn
from transformers import BertModel


BERT_HIDDEN = 768    # Dimension de sortie de bert-base
LATENT_DIM  = 256    # Dimension des espaces latents z_s et z_t


class DisentangledBertEncoder(nn.Module):
    """
    Encodeur BERT avec mécanisme de disentanglement explicite.

    Prend un texte tokenisé et produit deux vecteurs latents :
      - z_s : vecteur sémantique (sens du message, intention)
      - z_t : vecteur de style toxique (intensité, type de toxicité)

    Ces deux vecteurs sont contraints à être orthogonaux (indépendants)
    via la loss L_orth = |z_s^T · z_t| pendant l'entraînement.
    """

    def __init__(
        self,
        model_name:   str = "bert-base-uncased",
        latent_dim:   int = LATENT_DIM,
        dropout:      float = 0.2,
        freeze_layers: int = 6,
    ):
        super().__init__()

        # ── Encodeur BERT pré-entraîné ──────────────────────────
        self.bert = BertModel.from_pretrained(model_name)

        # Gel des premières couches BERT (transfert d'apprentissage)
        if freeze_layers > 0:
            for param in self.bert.embeddings.parameters():
                param.requires_grad = False
            for i, layer in enumerate(self.bert.encoder.layer):
                if i < freeze_layers:
                    for param in layer.parameters():
                        param.requires_grad = False

        self.dropout = nn.Dropout(dropout)

        # ── Projection sémantique : W_s · h + b_s ───────────────
        # z_s capture le SENS du texte, indépendamment du style
        self.semantic_head = nn.Sequential(
            nn.Linear(BERT_HIDDEN, latent_dim * 2),
            nn.LayerNorm(latent_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim * 2, latent_dim),
        )

        # ── Projection style toxique : W_t · h + b_t ────────────
        # z_t capture l'INTENSITÉ et le STYLE de la toxicité
        self.style_head = nn.Sequential(
            nn.Linear(BERT_HIDDEN, latent_dim * 2),
            nn.LayerNorm(latent_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim * 2, latent_dim),
        )

        # Initialisation Xavier pour une convergence stable
        self._init_weights()

    def _init_weights(self):
        for module in [self.semantic_head, self.style_head]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)

    def forward(
        self,
        input_ids:      torch.Tensor,   # (B, L)
        attention_mask: torch.Tensor,   # (B, L)
        token_type_ids: torch.Tensor,   # (B, L)
    ) -> dict:
        """
        Passe avant de l'encodeur.

        Retourne un dict contenant :
          h   : représentation brute [CLS] de BERT  (B, 768)
          z_s : vecteur sémantique                  (B, latent_dim)
          z_t : vecteur style toxique               (B, latent_dim)
        """
        # Encodage BERT — h_cls est la représentation globale
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        h = self.dropout(outputs.pooler_output)   # (B, 768)

        # Décomposition en deux espaces latents
        z_s = self.semantic_head(h)   # (B, latent_dim) — sémantique
        z_t = self.style_head(h)      # (B, latent_dim) — style toxique

        return {"h": h, "z_s": z_s, "z_t": z_t}

    def orthogonality_loss(self, z_s: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        """
        L_orth = mean(|z_s^T · z_t|) par exemple dans le batch.

        Mesure la dépendance entre z_s et z_t via le produit scalaire.
        Quand L_orth → 0, les deux représentations sont orthogonales
        (indépendantes), ce qui est l'objectif du disentanglement.

        Normalisation par la norme L2 pour que la loss soit bornée.
        """
        # Normalisation L2 pour stabilité
        z_s_norm = nn.functional.normalize(z_s, dim=-1)   # (B, D)
        z_t_norm = nn.functional.normalize(z_t, dim=-1)   # (B, D)

        # Produit scalaire par exemple : (B,)
        dot_product = (z_s_norm * z_t_norm).sum(dim=-1)

        # L_orth = moyenne des valeurs absolues
        return dot_product.abs().mean()
