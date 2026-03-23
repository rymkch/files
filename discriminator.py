"""
==============================================================
DISCRIMINATOR.PY — Discriminateur Adversarial + Classifieur Toxicité
==============================================================
Deux composants distincts :

1. ToxicityClassifier (tête de style)
   y = Sigmoid(W · z_t + b)
   L_tox = BCE(y, y_true)
   → Apprend la toxicité depuis z_t uniquement

2. Discriminator (adversarial)
   y = D(z_s)
   L_D  = CE(D(z_s), y)       ← discriminateur veut prédire y depuis z_s
   L_adv = -CE(D(z_s), y)     ← encodeur veut EMPÊCHER D de prédire y
   → Force z_s à ne PAS encoder la toxicité

L'entraînement adversarial fonctionne en min-max :
  - Le discriminateur MAXIMISE L_D (apprend à détecter toxicité dans z_s)
  - L'encodeur MINIMISE L_adv  (empêche z_s d'encoder la toxicité)
==============================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


LATENT_DIM  = 256
NUM_LABELS  = 6   # 6 catégories de toxicité (multi-label)


class ToxicityClassifier(nn.Module):
    """
    Classifieur de toxicité opérant sur z_t (vecteur de style).

    Architecture :
      z_t (latent_dim) → Linear → GELU → Dropout → Linear → Sigmoid
      → 6 probabilités (une par catégorie de toxicité)

    Loss associée :
      L_tox = BCEWithLogitsLoss(y_pred, y_true)

    Cette tête spécialise z_t à capturer la toxicité.
    Plus L_tox est faible, mieux z_t encode le style toxique.
    """

    def __init__(
        self,
        latent_dim: int = LATENT_DIM,
        num_labels: int = NUM_LABELS,
        dropout:    float = 0.2,
    ):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.LayerNorm(latent_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim // 2, num_labels),
            # Pas de Sigmoid ici — incluse dans BCEWithLogitsLoss
        )

        for layer in self.classifier:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, z_t: torch.Tensor) -> torch.Tensor:
        """
        Paramètres :
            z_t : vecteur de style toxique (B, latent_dim)

        Retourne :
            logits : scores bruts (B, num_labels) avant Sigmoid
        """
        return self.classifier(z_t)


class Discriminator(nn.Module):
    """
    Discriminateur adversarial opérant sur z_s (vecteur sémantique).

    Rôle : tenter de prédire la toxicité DEPUIS z_s.
    But  : l'encodeur apprend à contrecarrer le discriminateur,
           forçant z_s à ne plus encoder d'information sur la toxicité.

    Architecture :
      z_s (latent_dim) → Linear → LeakyReLU → Dropout → Linear → 1 logit
      → probabilité binaire (toxic / non-toxic)

    Deux losses antagonistes :
      L_D   = BCE(D(z_s), y)   → discriminateur tente de prédire y
      L_adv = -BCE(D(z_s), y)  → encodeur tente de tromper D
              = BCE(D(z_s), 1-y) dans la pratique (label flipping)

    Note : on utilise une classification BINAIRE ici (toxic/non-toxic)
    même si la détection est multi-label, car l'objectif est uniquement
    de s'assurer que z_s ne "fuit" pas d'information toxique.
    """

    def __init__(
        self,
        latent_dim:  int = LATENT_DIM,
        hidden_dim:  int = 128,
        dropout:     float = 0.3,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            # Pas de Sigmoid — incluse dans BCEWithLogitsLoss
        )

        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, z_s: torch.Tensor) -> torch.Tensor:
        """
        Paramètres :
            z_s : vecteur sémantique (B, latent_dim)

        Retourne :
            logit : score brut de toxicité (B, 1)
        """
        return self.net(z_s)

    @staticmethod
    def discriminator_loss(
        logits:  torch.Tensor,   # (B, 1) — sortie du discriminateur
        labels:  torch.Tensor,   # (B,)   — labels binaires toxique/non
    ) -> torch.Tensor:
        """
        L_D = BCE(D(z_s), y)
        Le discriminateur apprend à prédire la toxicité depuis z_s.
        """
        y_binary = (labels.sum(dim=-1) > 0).float().unsqueeze(-1)  # (B,1)
        return F.binary_cross_entropy_with_logits(logits, y_binary)

    @staticmethod
    def adversarial_loss(
        logits:  torch.Tensor,   # (B, 1) — sortie du discriminateur
        labels:  torch.Tensor,   # (B,)   — labels binaires
    ) -> torch.Tensor:
        """
        L_adv = -CE(D(z_s), y)
        L'encodeur tente de MAXIMISER l'erreur du discriminateur,
        ce qui revient à minimiser la loss avec les labels INVERSÉS.

        Si y=1 (toxique), on prédit 0 (non-toxique) → faux négatif forcé
        Si y=0 (non-toxique), on prédit 1 (toxique) → faux positif forcé
        Cela empêche D de trouver un signal toxique dans z_s.
        """
        y_binary   = (labels.sum(dim=-1) > 0).float().unsqueeze(-1)
        y_inverted = 1.0 - y_binary   # Labels inversés pour tromper D
        return F.binary_cross_entropy_with_logits(logits, y_inverted)
