"""
==============================================================
FULL_MODEL.PY — Modèle Complet de Détoxification
==============================================================
Assemble tous les composants :

  Encodeur  → DisentangledBertEncoder  (encoder.py)
  Classif.  → ToxicityClassifier       (discriminator.py)
  Discrim.  → Discriminator            (discriminator.py)
  Décodeur  → SemanticDecoder          (decoder.py)
  Neutral.  → StyleNeutralizer         (decoder.py)

Loss finale :
  L_enc = L_rec + λ1·L_tox + λ2·L_orth + λ3·L_adv
  L_total = L_enc + λ4·L_gen + λ5·L_sem  (si générateur activé)

Deux phases d'entraînement :
  Phase A : Optimise l'encodeur + classifieur + décodeur
  Phase B : Optimise le discriminateur seul (min-max)
==============================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertTokenizer

from encoder       import DisentangledBertEncoder
from discriminator import ToxicityClassifier, Discriminator
from decoder       import SemanticDecoder, StyleNeutralizer


LABEL_COLS = ["toxic","severe_toxic","obscene","threat","insult","identity_hate"]
LATENT_DIM = 256


class ToxicDetoxModel(nn.Module):
    """
    Modèle complet de détection ET détoxification de texte.

    Paramètres de loss (lambdas) :
        lambda_tox  : poids de L_tox  (classification toxicité)
        lambda_orth : poids de L_orth (orthogonalité z_s / z_t)
        lambda_adv  : poids de L_adv  (adversarial)
        lambda_rec  : poids de L_rec  (reconstruction)
    """

    def __init__(
        self,
        model_name:   str   = "bert-base-uncased",
        latent_dim:   int   = LATENT_DIM,
        num_labels:   int   = 6,
        freeze_layers: int  = 6,
        dropout:      float = 0.2,
        lambda_tox:   float = 1.0,
        lambda_orth:  float = 0.5,
        lambda_adv:   float = 0.3,
        lambda_rec:   float = 1.0,
        use_decoder:  bool  = True,   # Mettre False pour économiser la mémoire
    ):
        super().__init__()

        self.lambda_tox  = lambda_tox
        self.lambda_orth = lambda_orth
        self.lambda_adv  = lambda_adv
        self.lambda_rec  = lambda_rec
        self.use_decoder = use_decoder

        # ── Composants principaux ────────────────────────────────
        self.encoder    = DisentangledBertEncoder(
            model_name=model_name,
            latent_dim=latent_dim,
            dropout=dropout,
            freeze_layers=freeze_layers,
        )
        self.classifier  = ToxicityClassifier(latent_dim, num_labels, dropout)
        self.discriminator = Discriminator(latent_dim, dropout=dropout)
        self.neutralizer = StyleNeutralizer(latent_dim)

        if use_decoder:
            self.decoder = SemanticDecoder(latent_dim=latent_dim)
        else:
            self.decoder = None

    def encode(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
    ) -> dict:
        """Encode un texte en z_s et z_t."""
        return self.encoder(input_ids, attention_mask, token_type_ids)

    def classify(self, z_t: torch.Tensor) -> torch.Tensor:
        """
        Classifie la toxicité depuis z_t.
        Retourne les logits (B, num_labels).
        """
        return self.classifier(z_t)

    def forward(
        self,
        input_ids:      torch.Tensor,   # (B, L)
        attention_mask: torch.Tensor,   # (B, L)
        token_type_ids: torch.Tensor,   # (B, L)
        labels:         torch.Tensor,   # (B, 6) labels multi-label
        pos_weight:     torch.Tensor = None,
    ) -> dict:
        """
        Passe avant complète — calcule toutes les losses.

        Retourne un dict avec :
          logits       : prédictions de toxicité (B, 6)
          z_s, z_t     : vecteurs latents
          loss_total   : loss totale de l'encodeur
          loss_tox     : L_tox (classification)
          loss_orth    : L_orth (orthogonalité)
          loss_adv     : L_adv (adversarial)
          loss_rec     : L_rec (reconstruction, si décodeur activé)
        """
        # ── 1. Encodage disentanglé ──────────────────────────────
        enc = self.encode(input_ids, attention_mask, token_type_ids)
        z_s, z_t = enc["z_s"], enc["z_t"]

        # ── 2. L_tox : classification toxicité depuis z_t ────────
        # y = Sigmoid(W·z_t + b) → L_tox = BCE(y, y_true)
        tox_logits = self.classify(z_t)   # (B, 6)
        criterion_tox = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        loss_tox = criterion_tox(tox_logits, labels)

        # ── 3. L_orth : orthogonalité z_s / z_t ─────────────────
        # L_orth = |z_s^T · z_t| → 0 si indépendants
        loss_orth = self.encoder.orthogonality_loss(z_s, z_t)

        # ── 4. L_adv : adversarial depuis z_s ───────────────────
        # Le discriminateur tente de prédire y depuis z_s
        # L'encodeur veut que le discriminateur échoue
        disc_logits = self.discriminator(z_s.detach())   # détaché pour Phase B
        loss_adv = Discriminator.adversarial_loss(disc_logits, labels)

        # ── 5. L_rec : reconstruction (si décodeur activé) ──────
        loss_rec = torch.tensor(0.0, device=z_s.device)
        if self.use_decoder and self.decoder is not None:
            # Reconstruction de la séquence depuis [z_s, z_t]
            # On utilise les input_ids comme cibles (auto-encodeur)
            tgt_in  = input_ids[:, :-1]   # tokens d'entrée (sans dernier)
            tgt_out = input_ids[:, 1:]    # tokens cibles (sans premier)
            rec_logits = self.decoder(z_s, z_t, tgt_in)
            loss_rec = self.decoder.reconstruction_loss(rec_logits, tgt_out)

        # ── 6. Mise à jour du vecteur neutre ─────────────────────
        is_toxic = labels[:, 0]   # Utilise le label "toxic" comme référence
        self.neutralizer.update_neutral_vector(z_t, is_toxic)

        # ── 7. Loss totale de l'encodeur ─────────────────────────
        # L_enc = L_rec + λ1·L_tox + λ2·L_orth + λ3·L_adv
        loss_total = (
            self.lambda_rec  * loss_rec  +
            self.lambda_tox  * loss_tox  +
            self.lambda_orth * loss_orth +
            self.lambda_adv  * loss_adv
        )

        return {
            "logits":      tox_logits,
            "z_s":         z_s,
            "z_t":         z_t,
            "loss_total":  loss_total,
            "loss_tox":    loss_tox,
            "loss_orth":   loss_orth,
            "loss_adv":    loss_adv,
            "loss_rec":    loss_rec,
        }

    def discriminator_step(
        self,
        z_s:    torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Calcule L_D pour la mise à jour du discriminateur uniquement.
        Utilisé dans la Phase B de l'entraînement.

        L_D = CE(D(z_s), y)
        """
        disc_logits = self.discriminator(z_s)
        return Discriminator.discriminator_loss(disc_logits, labels)

    @torch.no_grad()
    def detoxify(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
        alpha:          float = 1.0,   # 1.0 = détoxification totale
    ) -> dict:
        """
        Détoxifie un texte en remplaçant z_t par z_neutral.

        Retourne les vecteurs latents originaux et détoxifiés.
        Le texte détoxifié est reconstruit par le décodeur si disponible.

        Paramètres :
            alpha : intensité de détoxification (0=original, 1=total)
        """
        self.eval()
        enc = self.encode(input_ids, attention_mask, token_type_ids)
        z_s, z_t = enc["z_s"], enc["z_t"]

        # Neutralisation du style
        # z_t_detox = (1-alpha)*z_t + alpha*z_neutral
        z_t_detox = self.neutralizer(z_t, alpha=alpha)

        result = {
            "z_s":       z_s,
            "z_t_orig":  z_t,
            "z_t_detox": z_t_detox,
            "tox_probs_original":  torch.sigmoid(self.classify(z_t)),
            "tox_probs_detoxified": torch.sigmoid(self.classify(z_t_detox)),
        }

        # Reconstruction du texte détoxifié (si décodeur disponible)
        if self.use_decoder and self.decoder is not None:
            # Génération greedy depuis [z_s, z_t_detox]
            result["detoxified_ids"] = self._greedy_decode(z_s, z_t_detox)

        return result

    def _greedy_decode(
        self,
        z_s:      torch.Tensor,
        z_t:      torch.Tensor,
        max_len:  int = 128,
        bos_id:   int = 101,   # [CLS] de BERT
        eos_id:   int = 102,   # [SEP] de BERT
    ) -> torch.Tensor:
        """
        Décodage greedy autorégressif depuis [z_s, z_t].
        Génère token par token jusqu'à [SEP] ou max_len.
        """
        B      = z_s.shape[0]
        device = z_s.device

        # Démarre avec le token [CLS]
        generated = torch.full((B, 1), bos_id, dtype=torch.long, device=device)

        for _ in range(max_len - 1):
            logits = self.decoder(z_s, z_t, generated)   # (B, t, V)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # (B, 1)
            generated  = torch.cat([generated, next_token], dim=1)

            # Arrêt si tous les exemples du batch ont généré [SEP]
            if (next_token == eos_id).all():
                break

        return generated   # (B, L_generated)

    def count_parameters(self) -> dict:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}
