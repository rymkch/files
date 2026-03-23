"""
==============================================================
ÉTAPE 2 — TOKENISATION ET DATASET PYTORCH
==============================================================
Ce script définit :
  - ToxicDataset : classe Dataset PyTorch qui tokenise les
    commentaires avec le tokenizer BERT
  - get_dataloaders() : crée les DataLoaders train/val/test
    avec stratification multi-label

Pourquoi BERT ?
  BERT (Bidirectional Encoder Representations from Transformers)
  lit le contexte dans les deux sens (gauche→droite ET droite→
  gauche), ce qui lui permet de saisir le sens réel des mots
  en contexte — essentiel pour distinguer l'ironie, le sarcasme
  ou la toxicité implicite.
==============================================================
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer
from sklearn.model_selection import train_test_split
from typing import Optional


# Labels multi-label du dataset Jigsaw
LABEL_COLS = [
    "toxic", "severe_toxic", "obscene",
    "threat", "insult", "identity_hate"
]

# Modèle pré-entraîné à utiliser
BERT_MODEL_NAME = "bert-base-uncased"

# Longueur maximale de séquence pour BERT
# (512 est le maximum absolu ; 256 est un bon compromis vitesse/performance)
MAX_LEN = 256


# ──────────────────────────────────────────────
# 2.1  CLASSE DATASET
# ──────────────────────────────────────────────
class ToxicDataset(Dataset):
    """
    Dataset PyTorch pour la classification multi-label de toxicité.

    Pour chaque commentaire, le tokenizer BERT produit :
      - input_ids      : indices des tokens dans le vocabulaire BERT
      - attention_mask : 1 pour les vrais tokens, 0 pour le padding
      - token_type_ids : segment IDs (utile pour les paires de phrases)

    Les labels sont un vecteur binaire de longueur 6 (un bit par
    catégorie de toxicité).
    """

    def __init__(
        self,
        texts: list[str],
        labels: Optional[np.ndarray],   # None pour le dataset de test
        tokenizer: BertTokenizer,
        max_len: int = MAX_LEN,
    ):
        self.texts     = texts
        self.labels    = labels          # shape (N, 6) ou None
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self) -> int:
        """Retourne le nombre d'exemples dans le dataset."""
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        """
        Retourne un dictionnaire avec les tenseurs BERT pour
        l'exemple à l'indice `idx`.
        """
        text = str(self.texts[idx])

        # Tokenisation avec padding/troncature automatique
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,   # Ajoute [CLS] et [SEP]
            max_length=self.max_len,
            padding="max_length",      # Complète jusqu'à max_len
            truncation=True,           # Tronque si > max_len
            return_attention_mask=True,
            return_tensors="pt",       # Retourne des tenseurs PyTorch
        )

        item = {
            # [1, max_len] → on enlève la dimension batch (squeeze)
            "input_ids":      encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "token_type_ids": encoding["token_type_ids"].squeeze(0),
        }

        # Ajout des labels uniquement si disponibles (pas pour le test)
        if self.labels is not None:
            item["labels"] = torch.tensor(
                self.labels[idx], dtype=torch.float
            )  # float pour BCELoss

        return item


# ──────────────────────────────────────────────
# 2.2  CRÉATION DES DATALOADERS
# ──────────────────────────────────────────────
def get_dataloaders(
    df_train_clean: pd.DataFrame,
    df_test: Optional[pd.DataFrame] = None,
    val_size: float = 0.1,
    batch_size: int = 16,
    num_workers: int = 2,
    random_state: int = 42,
) -> dict:
    """
    Crée les DataLoaders PyTorch pour train, validation et test.

    Stratégie de split :
      - 90% entraînement / 10% validation (par défaut)
      - Split aléatoire stratifié sur le label 'toxic' pour
        conserver le ratio de classes dans chaque split

    Paramètres :
        df_train_clean : DataFrame nettoyé avec labels
        df_test        : DataFrame de test sans labels (optionnel)
        val_size       : proportion pour la validation
        batch_size     : taille des mini-batchs
        num_workers    : threads de chargement parallèle

    Retourne :
        dict avec les clés 'train', 'val', et optionnellement 'test'
    """
    # Chargement du tokenizer BERT (vocabulaire pré-entraîné)
    print(f"🔤 Chargement du tokenizer : {BERT_MODEL_NAME}")
    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_NAME)

    # Séparation textes / labels
    texts  = df_train_clean["comment_text"].tolist()
    labels = df_train_clean[LABEL_COLS].values  # shape (N, 6)

    # Split train / validation (stratifié sur la colonne 'toxic')
    stratify_col = df_train_clean["toxic"].values
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels,
        test_size=val_size,
        random_state=random_state,
        stratify=stratify_col,
    )

    print(f"📦 Train   : {len(train_texts):,} exemples")
    print(f"📦 Val     : {len(val_texts):,} exemples")

    # Création des Datasets
    train_dataset = ToxicDataset(train_texts, train_labels, tokenizer)
    val_dataset   = ToxicDataset(val_texts,   val_labels,   tokenizer)

    # DataLoaders : gèrent le batching, le shuffle et le chargement
    loaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,          # Mélange les données à chaque époque
            num_workers=num_workers,
            pin_memory=True,       # Accélère le transfert CPU→GPU
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=batch_size * 2,   # Batch plus grand en inférence
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
        "tokenizer": tokenizer,    # Réutilisé dans les étapes suivantes
    }

    # DataLoader de test (si fourni)
    if df_test is not None:
        test_texts   = df_test["comment_text"].tolist()
        test_dataset = ToxicDataset(test_texts, labels=None, tokenizer=tokenizer)
        loaders["test"] = DataLoader(
            test_dataset,
            batch_size=batch_size * 2,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )
        print(f"📦 Test    : {len(test_texts):,} exemples")

    return loaders


# ──────────────────────────────────────────────
# TEST RAPIDE
# ──────────────────────────────────────────────
if __name__ == "__main__":
    # Simulation d'un petit DataFrame pour vérifier le pipeline
    sample_data = {
        "comment_text": [
            "This is a great article!",
            "You are stupid and I hate you.",
            "Neutral comment here.",
        ],
        "toxic":         [0, 1, 0],
        "severe_toxic":  [0, 0, 0],
        "obscene":       [0, 1, 0],
        "threat":        [0, 0, 0],
        "insult":        [0, 1, 0],
        "identity_hate": [0, 0, 0],
    }
    df_sample = pd.DataFrame(sample_data)

    loaders = get_dataloaders(df_sample, val_size=0.33, batch_size=2, num_workers=0)

    # Vérification d'un batch
    batch = next(iter(loaders["train"]))
    print("\n🔍 Vérification d'un batch :")
    print(f"  input_ids shape      : {batch['input_ids'].shape}")
    print(f"  attention_mask shape : {batch['attention_mask'].shape}")
    print(f"  labels shape         : {batch['labels'].shape}")
    print("✅ Dataset et DataLoader fonctionnels.")
