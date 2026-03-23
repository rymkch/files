"""
==============================================================
ÉTAPE 1 — TÉLÉCHARGEMENT ET PRÉPARATION DES DONNÉES
==============================================================
Ce script télécharge le dataset Jigsaw Toxic Comment depuis
Kaggle et prépare les fichiers CSV pour l'entraînement.

Dataset : https://www.kaggle.com/datasets/julian3833/
          jigsaw-toxic-comment-classification-challenge

Labels disponibles :
  - toxic          → commentaire globalement toxique
  - severe_toxic   → toxicité extrême / insultes graves
  - obscene        → langage obscène / vulgaire
  - threat         → menaces directes
  - insult         → insultes personnelles
  - identity_hate  → haine basée sur l'identité (race, religion…)
==============================================================
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ──────────────────────────────────────────────
# 1.1  TÉLÉCHARGEMENT VIA KAGGLE API
# ──────────────────────────────────────────────
def download_dataset():
    """
    Télécharge le dataset depuis Kaggle.
    Prérequis : avoir un fichier ~/.kaggle/kaggle.json
    avec nos identifiants API Kaggle.
    """
    print("📥 Téléchargement du dataset Jigsaw depuis Kaggle...")
    os.system(
        "kaggle datasets download -d julian3833/"
        "jigsaw-toxic-comment-classification-challenge "
        "--unzip -p ./data"
    )
    print("✅ Dataset téléchargé dans ./data/")


# ──────────────────────────────────────────────
# 1.2  CHARGEMENT ET INSPECTION DES DONNÉES
# ──────────────────────────────────────────────
def load_data(data_dir: str = "./data") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Charge les fichiers train.csv et test.csv.
    Retourne :
        df_train : DataFrame d'entraînement avec les labels
        df_test  : DataFrame de test sans labels
    """
    train_path = os.path.join(data_dir, "train.csv")
    test_path  = os.path.join(data_dir, "test.csv")

    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"Fichier introuvable : {train_path}\n"
            "Lancez d'abord download_dataset() ou placez les CSV dans ./data/"
        )

    df_train = pd.read_csv(train_path)
    df_test  = pd.read_csv(test_path)

    print(f"✅ Train : {df_train.shape[0]:,} lignes × {df_train.shape[1]} colonnes")
    print(f"✅ Test  : {df_test.shape[0]:,} lignes × {df_test.shape[1]} colonnes")
    return df_train, df_test


# ──────────────────────────────────────────────
# 1.3  ANALYSE EXPLORATOIRE (EDA)
# ──────────────────────────────────────────────
LABEL_COLS = [
    "toxic", "severe_toxic", "obscene",
    "threat", "insult", "identity_hate"
]


def explore_data(df: pd.DataFrame, save_dir: str = "./outputs"):
    """
    Analyse exploratoire :
      - Distribution des labels
      - Taux de déséquilibre des classes
      - Longueur des commentaires
      - Co-occurrences entre labels
    """
    os.makedirs(save_dir, exist_ok=True)

    # --- Distribution des labels ---
    label_counts = df[LABEL_COLS].sum().sort_values(ascending=False)
    label_pct    = (label_counts / len(df) * 100).round(2)

    print("\n📊 Répartition des labels :")
    for label, count in label_counts.items():
        print(f"  {label:15s} : {count:6,} ({label_pct[label]:.2f}%)")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Graphe 1 : Nombre de commentaires par label
    axes[0].bar(label_counts.index, label_counts.values, color="steelblue")
    axes[0].set_title("Nombre de commentaires par label")
    axes[0].set_ylabel("Nombre d'exemples")
    axes[0].tick_params(axis="x", rotation=30)

    # Graphe 2 : Pourcentage (déséquilibre)
    axes[1].bar(label_pct.index, label_pct.values, color="salmon")
    axes[1].set_title("Pourcentage de commentaires toxiques par label")
    axes[1].set_ylabel("% du dataset")
    axes[1].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "label_distribution.png"), dpi=150)
    plt.close()
    print(f"📈 Graphe sauvegardé : {save_dir}/label_distribution.png")

    # --- Longueur des commentaires ---
    df = df.copy()
    df["comment_len"] = df["comment_text"].str.split().str.len()
    print(f"\n📝 Longueur moyenne des commentaires : {df['comment_len'].mean():.0f} mots")
    print(f"   Médiane  : {df['comment_len'].median():.0f} | Max : {df['comment_len'].max()}")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(df["comment_len"].clip(upper=300), bins=60, color="teal", edgecolor="white")
    ax.set_title("Distribution des longueurs de commentaires (mots)")
    ax.set_xlabel("Nombre de mots (plafonné à 300)")
    ax.set_ylabel("Fréquence")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "comment_length.png"), dpi=150)
    plt.close()

    # --- Heatmap de co-occurrence ---
    corr = df[LABEL_COLS].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Corrélation entre les labels (co-occurrence)")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "label_correlation.png"), dpi=150)
    plt.close()
    print(f"📈 Heatmap sauvegardée : {save_dir}/label_correlation.png")

    return df


# ──────────────────────────────────────────────
# 1.4  NETTOYAGE DES DONNÉES
# ──────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Nettoyage minimal pour BERT :
      - Suppression des NaN dans comment_text
      - Suppression des doublons
      - Troncature à 512 tokens (approximation en mots)

    Note : BERT gère lui-même la tokenisation ;
    un nettoyage agressif (lower, regex) n'est pas nécessaire.
    """
    df = df.copy()

    # Supprimer les lignes sans texte
    before = len(df)
    df = df.dropna(subset=["comment_text"])
    df = df.drop_duplicates(subset=["comment_text"])
    print(f"🧹 Nettoyage : {before - len(df)} lignes supprimées → {len(df):,} restantes")

    # Remplir les NaN de labels par 0 (commentaires propres)
    df[LABEL_COLS] = df[LABEL_COLS].fillna(0).astype(int)

    return df


# ──────────────────────────────────────────────
# 1.5  SAUVEGARDE DES DONNÉES NETTOYÉES
# ──────────────────────────────────────────────
def save_cleaned(df: pd.DataFrame, out_path: str = "./data/train_clean.csv"):
    """Sauvegarde le DataFrame nettoyé pour les étapes suivantes."""
    df.to_csv(out_path, index=False)
    print(f"💾 Données nettoyées sauvegardées : {out_path}")


# ──────────────────────────────────────────────
# POINT D'ENTRÉE
# ──────────────────────────────────────────────
if __name__ == "__main__":
    # Étape 1 : Téléchargement (commenter si déjà fait)
    # download_dataset()

    # Étape 2 : Chargement
    df_train, df_test = load_data("./data")

    # Étape 3 : EDA
    df_train = explore_data(df_train, save_dir="./outputs")

    # Étape 4 : Nettoyage
    df_clean = clean_data(df_train)

    # Étape 5 : Sauvegarde
    save_cleaned(df_clean, "./data/train_clean.csv")

    print("\n✅ Étape 1 terminée — données prêtes pour l'entraînement.")
