"""
==============================================================
MAIN_FULL.PY — Pipeline Complet du Modèle Disentanglé
==============================================================
Lance l'entraînement du modèle complet avec :
  - Encodeur BERT disentanglé (z_s + z_t)
  - Classifieur de toxicité sur z_t
  - Discriminateur adversarial sur z_s
  - Décodeur de reconstruction
  - Neutraliseur de style

USAGE :
  python main_full.py --epochs 4 --batch_size 8 --use_decoder
==============================================================
"""

import argparse
import os
import torch
import pandas as pd

from dataset      import get_dataloaders, LABEL_COLS
from full_model   import ToxicDetoxModel
from trainer_full import train_full


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",       type=str,   default="./data")
    p.add_argument("--output_dir",     type=str,   default="./outputs_full")
    p.add_argument("--checkpoint_dir", type=str,   default="./checkpoints_full")
    p.add_argument("--epochs",         type=int,   default=4)
    p.add_argument("--batch_size",     type=int,   default=8)
    p.add_argument("--max_len",        type=int,   default=128)
    p.add_argument("--freeze_layers",  type=int,   default=6)
    p.add_argument("--latent_dim",     type=int,   default=256)
    p.add_argument("--lambda_tox",     type=float, default=1.0)
    p.add_argument("--lambda_orth",    type=float, default=0.5)
    p.add_argument("--lambda_adv",     type=float, default=0.3)
    p.add_argument("--lambda_rec",     type=float, default=1.0)
    p.add_argument("--use_decoder",    action="store_true")
    p.add_argument("--use_pos_weight", action="store_true")
    return p.parse_args()


def compute_pos_weight(df, device):
    counts  = df[LABEL_COLS].sum()
    weights = ((len(df) - counts) / counts).clip(upper=50)
    return torch.tensor(weights.values, dtype=torch.float).to(device)


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n{'='*55}")
    print(f"  MODÈLE DISENTANGLÉ — Pipeline complet")
    print(f"  Device : {device}")
    print(f"{'='*55}\n")

    # Chargement des données nettoyées
    clean_path = os.path.join(args.data_dir, "train_clean.csv")
    if not os.path.exists(clean_path):
        raise FileNotFoundError(
            "Lance d'abord main.py pour créer train_clean.csv"
        )
    df_clean = pd.read_csv(clean_path)
    print(f"✅ {len(df_clean):,} commentaires chargés\n")

    # DataLoaders
    loaders = get_dataloaders(
        df_clean, batch_size=args.batch_size, num_workers=0
    )

    # Modèle complet
    print("🧠 Construction du modèle disentanglé...")
    model = ToxicDetoxModel(
        latent_dim=args.latent_dim,
        freeze_layers=args.freeze_layers,
        lambda_tox=args.lambda_tox,
        lambda_orth=args.lambda_orth,
        lambda_adv=args.lambda_adv,
        lambda_rec=args.lambda_rec,
        use_decoder=args.use_decoder,
    ).to(device)

    stats = model.count_parameters()
    print(f"  Paramètres totaux     : {stats['total']:,}")
    print(f"  Paramètres entraîn.   : {stats['trainable']:,}\n")

    # Poids des classes
    pos_weight = compute_pos_weight(df_clean, device) if args.use_pos_weight else None

    # Entraînement
    train_full(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        device=device,
        epochs=args.epochs,
        pos_weight=pos_weight,
        save_dir=args.checkpoint_dir,
    )

    print("\n✅ Pipeline terminé !")


if __name__ == "__main__":
    main()
