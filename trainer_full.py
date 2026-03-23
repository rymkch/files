"""
==============================================================
TRAINER_FULL.PY — Entraînement du Modèle Disentanglé Complet
==============================================================
Entraînement en deux phases alternées par batch :

  Phase A — Encodeur + Classifieur + Décodeur :
    Minimise L_enc = L_rec + λ1·L_tox + λ2·L_orth + λ3·L_adv
    Paramètres mis à jour : encodeur, classifieur, décodeur, neutraliseur

  Phase B — Discriminateur :
    Minimise L_D = BCE(D(z_s), y)
    Paramètres mis à jour : discriminateur uniquement

  L'alternance Phase A / Phase B est le cœur de l'entraînement
  adversarial (similaire à un GAN).
==============================================================
"""

import os, json, time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import roc_auc_score, f1_score
from tqdm import tqdm
import matplotlib.pyplot as plt

from full_model import ToxicDetoxModel

LABEL_COLS = ["toxic","severe_toxic","obscene","threat","insult","identity_hate"]


def compute_metrics(y_true, y_probs, threshold=0.5):
    y_pred = (y_probs >= threshold).astype(int)
    try:
        roc_auc = roc_auc_score(y_true, y_probs, average="macro")
    except:
        roc_auc = 0.0
    f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)
    return {"roc_auc_macro": roc_auc, "f1_micro": f1}


@torch.no_grad()
def evaluate_full(model, loader, device):
    """Évalue le modèle complet sur un DataLoader."""
    model.eval()
    all_probs, all_labels = [], []
    total_losses = {
        "loss_total": 0, "loss_tox": 0,
        "loss_orth": 0,  "loss_adv": 0, "loss_rec": 0
    }

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels         = batch["labels"].to(device)

        out = model(input_ids, attention_mask, token_type_ids, labels)

        for k in total_losses:
            total_losses[k] += out[k].item()

        probs = torch.sigmoid(out["logits"])
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    n = len(loader)
    avg_losses = {k: v / n for k, v in total_losses.items()}
    all_probs  = np.vstack(all_probs)
    all_labels = np.vstack(all_labels)
    metrics    = compute_metrics(all_labels, all_probs)
    return {**avg_losses, **metrics}


def train_full(
    model:          ToxicDetoxModel,
    train_loader:   DataLoader,
    val_loader:     DataLoader,
    device:         torch.device,
    epochs:         int   = 4,
    lr_encoder:     float = 2e-5,   # LR plus faible pour BERT
    lr_other:       float = 1e-4,   # LR plus élevé pour les nouvelles couches
    lr_disc:        float = 1e-4,   # LR du discriminateur
    warmup_ratio:   float = 0.1,
    patience:       int   = 2,
    save_dir:       str   = "./checkpoints_full",
    disc_steps:     int   = 1,      # Nb de steps discriminateur par step encodeur
    pos_weight:     torch.Tensor = None,
) -> dict:
    """
    Boucle d'entraînement adversarial complète.

    Stratégie d'optimisation :
      - Paramètres BERT      : lr=2e-5  (fine-tuning prudent)
      - Autres paramètres    : lr=1e-4  (têtes de projection, décodeur)
      - Discriminateur       : lr=1e-4  (optimiseur séparé)

    Alternance par batch :
      1. Forward complet → calcul de L_enc
      2. Backward L_enc → mise à jour encodeur/classifieur/décodeur
      3. Forward discriminateur → calcul de L_D
      4. Backward L_D → mise à jour discriminateur uniquement
    """
    os.makedirs(save_dir, exist_ok=True)

    # ── Paramètres groupés par LR ────────────────────────────────
    bert_params  = list(model.encoder.bert.parameters())
    bert_ids     = set(id(p) for p in bert_params)
    
    disc_ids = set(id(p) for p in model.discriminator.parameters())

    other_params = [
        p for p in model.parameters()
        if id(p) not in bert_ids
        and id(p) not in disc_ids
        and p.requires_grad
    ]
    disc_params  = list(model.discriminator.parameters())

    # Optimiseur A : encodeur + classifieur + décodeur
    optimizer_A = AdamW([
        {"params": [p for p in bert_params if p.requires_grad], "lr": lr_encoder},
        {"params": other_params, "lr": lr_other},
    ], weight_decay=0.01)

    # Optimiseur B : discriminateur uniquement
    optimizer_B = AdamW(disc_params, lr=lr_disc, weight_decay=0.01)

    total_steps  = len(train_loader) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler_A  = get_linear_schedule_with_warmup(
        optimizer_A, warmup_steps, total_steps
    )

    history = {
        "train_loss_total": [], "train_loss_tox":  [],
        "train_loss_orth":  [], "train_loss_adv":  [],
        "train_loss_rec":   [], "train_loss_disc":  [],
        "val_roc_auc":      [], "val_f1_micro":     [],
    }
    best_auc, no_improve = 0.0, 0

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()

        epoch_losses = {k: 0.0 for k in [
            "loss_total","loss_tox","loss_orth","loss_adv","loss_rec","loss_disc"
        ]}

        progress = tqdm(train_loader, desc=f"Époque {epoch}/{epochs}", leave=False)

        for step, batch in enumerate(progress):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels         = batch["labels"].to(device)

            # ════════════════════════════════════════════════
            # PHASE A — Mise à jour de l'encodeur
            # Minimise L_enc = L_rec + λ1·L_tox + λ2·L_orth + λ3·L_adv
            # ════════════════════════════════════════════════
            optimizer_A.zero_grad()

            out       = model(input_ids, attention_mask, token_type_ids,
                              labels, pos_weight=pos_weight)
            loss_enc  = out["loss_total"]
            loss_enc.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer_A.step()
            scheduler_A.step()

            # ════════════════════════════════════════════════
            # PHASE B — Mise à jour du discriminateur
            # Minimise L_D = CE(D(z_s), y)
            # z_s est détaché → gradients ne remontent pas dans l'encodeur
            # ════════════════════════════════════════════════
            for _ in range(disc_steps):
                optimizer_B.zero_grad()

                with torch.no_grad():
                    enc_out = model.encode(input_ids, attention_mask, token_type_ids)
                    z_s     = enc_out["z_s"]

                loss_disc = model.discriminator_step(z_s, labels)
                loss_disc.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.discriminator.parameters(), max_norm=1.0
                )
                optimizer_B.step()

            # Accumulation des losses pour l'affichage
            epoch_losses["loss_total"] += out["loss_total"].item()
            epoch_losses["loss_tox"]   += out["loss_tox"].item()
            epoch_losses["loss_orth"]  += out["loss_orth"].item()
            epoch_losses["loss_adv"]   += out["loss_adv"].item()
            epoch_losses["loss_rec"]   += out["loss_rec"].item()
            epoch_losses["loss_disc"]  += loss_disc.item()

            progress.set_postfix({
                "L_enc": f"{out['loss_total'].item():.3f}",
                "L_D":   f"{loss_disc.item():.3f}",
                "AUC":   f"---",
            })

        # ── Moyennes sur l'époque ─────────────────────────────────
        n = len(train_loader)
        avg = {k: v / n for k, v in epoch_losses.items()}

        # ── Évaluation sur la validation ──────────────────────────
        val_metrics = evaluate_full(model, val_loader, device)

        elapsed = time.time() - t0
        print(f"\n[Époque {epoch}] ⏱ {elapsed:.0f}s")
        print(f"  L_total={avg['loss_total']:.4f} | L_tox={avg['loss_tox']:.4f} | "
              f"L_orth={avg['loss_orth']:.4f} | L_adv={avg['loss_adv']:.4f} | "
              f"L_rec={avg['loss_rec']:.4f} | L_D={avg['loss_disc']:.4f}")
        print(f"  Val ROC-AUC={val_metrics['roc_auc_macro']:.4f} | "
              f"Val F1={val_metrics['f1_micro']:.4f}")

        # Historique
        history["train_loss_total"].append(avg["loss_total"])
        history["train_loss_tox"].append(avg["loss_tox"])
        history["train_loss_orth"].append(avg["loss_orth"])
        history["train_loss_adv"].append(avg["loss_adv"])
        history["train_loss_rec"].append(avg["loss_rec"])
        history["train_loss_disc"].append(avg["loss_disc"])
        history["val_roc_auc"].append(val_metrics["roc_auc_macro"])
        history["val_f1_micro"].append(val_metrics["f1_micro"])

        # Sauvegarde du meilleur modèle
        if val_metrics["roc_auc_macro"] > best_auc:
            best_auc   = val_metrics["roc_auc_macro"]
            no_improve = 0
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "best_auc":    best_auc,
                "metrics":     val_metrics,
            }, os.path.join(save_dir, "best_full_model.pt"))
            print(f"  💾 Meilleur modèle sauvegardé (ROC-AUC: {best_auc:.4f})")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  🛑 Early stopping à l'époque {epoch}")
                break

    with open(os.path.join(save_dir, "history_full.json"), "w") as f:
        json.dump(history, f, indent=2)

    # Courbes d'entraînement
    _plot_full_curves(history, save_dir)
    print(f"\n✅ Entraînement terminé. Meilleure ROC-AUC : {best_auc:.4f}")
    return history


def _plot_full_curves(history: dict, save_dir: str):
    """Trace les courbes de toutes les losses."""
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(history["train_loss_total"]) + 1)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    pairs = [
        ("train_loss_total", "Loss totale encodeur"),
        ("train_loss_tox",   "L_tox (classification)"),
        ("train_loss_orth",  "L_orth (orthogonalité)"),
        ("train_loss_adv",   "L_adv (adversarial)"),
        ("train_loss_rec",   "L_rec (reconstruction)"),
        ("train_loss_disc",  "L_D (discriminateur)"),
    ]
    colors = ["#2ecc71","#e74c3c","#3498db","#9b59b6","#f39c12","#1abc9c"]

    for ax, (key, title), color in zip(axes, pairs, colors):
        ax.plot(epochs, history[key], color=color, lw=2, marker="o")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Époque")
        ax.grid(True, alpha=0.3)

    plt.suptitle("Courbes d'entraînement — Modèle Disentanglé", fontsize=14)
    plt.tight_layout()
    path = os.path.join(save_dir, "training_curves_full.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📈 Courbes sauvegardées : {path}")
