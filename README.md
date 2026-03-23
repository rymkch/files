# 🛡️ BERT Toxic Comment Classifier

Détection de toxicité multi-label avec BERT fine-tuné sur le dataset
[Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/datasets/julian3833/jigsaw-toxic-comment-classification-challenge).

---

## 📁 Structure du projet

```
bert_toxicity/
├── requirements.txt          # Dépendances Python
├── 1_data_preparation.py     # Téléchargement, EDA, nettoyage
├── 2_dataset.py              # ToxicDataset + DataLoaders PyTorch
├── 3_model.py                # Architecture BertForToxicClassification
├── 4_train.py                # Boucle d'entraînement + métriques
├── 5_evaluate.py             # Évaluation finale + visualisations
└── main.py                   # Orchestrateur du pipeline complet
```

---

## 🚀 Installation et lancement

```bash
# 1. Installer les dépendances
pip install -r requirements.txt

# 2. Configurer l'API Kaggle (~/.kaggle/kaggle.json)
# Voir : https://github.com/Kaggle/kaggle-api#api-credentials

# 3. Lancer le pipeline complet
python main.py \
  --epochs 4 \
  --batch_size 16 \
  --lr 2e-5 \
  --freeze_layers 6 \
  --use_pos_weight

# 4. Pour sauter l'entraînement (checkpoint existant)
python main.py --skip_train
```

---

## 🏷️ Labels de toxicité

| Label           | Description                            | % dans le train |
|-----------------|----------------------------------------|-----------------|
| `toxic`         | Commentaire globalement toxique        | ~9.6%           |
| `severe_toxic`  | Insultes graves / propos extrêmes      | ~1.0%           |
| `obscene`       | Langage obscène ou vulgaire            | ~5.3%           |
| `threat`        | Menaces directes                       | ~0.3%           |
| `insult`        | Insultes personnelles                  | ~4.9%           |
| `identity_hate` | Haine basée sur l'identité            | ~0.9%           |

> Un commentaire peut appartenir à **plusieurs catégories simultanément** (multi-label).

---

## 📐 Architecture du modèle

```
[Texte brut]
     ↓ BertTokenizer (WordPiece)
[input_ids, attention_mask, token_type_ids]
     ↓ bert-base-uncased (110M params, 12 couches)
[pooler_output] — vecteur [CLS] de 768 dimensions
     ↓ Dropout(0.3)
[Linear(768 → 6)]
     ↓ (BCEWithLogitsLoss = Sigmoid + BCE pendant la loss)
[6 probabilités indépendantes]
```

---

## 📊 Métriques expliquées

### Métriques principales

| Métrique | Formule | Pourquoi l'utiliser |
|---|---|---|
| **ROC-AUC** | Aire sous courbe ROC | Robuste au déséquilibre, évalue le ranking |
| **PR-AUC** | Aire sous courbe P-R | Meilleure sur classes très rares |
| **F1 micro** | 2·P·R/(P+R) global | Équilibre précision/rappel tous labels |
| **F1 macro** | Moyenne F1 par label | Pénalise les petites classes |
| **Précision** | TP/(TP+FP) | % prédictions correctes parmi les positifs |
| **Rappel** | TP/(TP+FN) | % vrais positifs détectés |

### Performances attendues (BERT fine-tuné)

| Métrique | Score attendu |
|---|---|
| ROC-AUC macro | > 0.98 |
| PR-AUC macro  | > 0.75 |
| F1 micro      | > 0.75 |

---

## ⚙️ Hyperparamètres recommandés

| Paramètre | Valeur | Raison |
|---|---|---|
| `lr` | 2e-5 | Standard BERT (plage 1e-5 à 5e-5) |
| `batch_size` | 16 | Bon compromis mémoire/convergence |
| `max_len` | 256 | 95e percentile des longueurs |
| `epochs` | 3–4 | BERT converge vite ; au-delà → overfitting |
| `freeze_layers` | 6 | Gèle la moitié basse → régularisation |
| `dropout` | 0.3 | Légèrement plus élevé que 0.1 BERT par défaut |

---

## 📈 Fichiers produits

```
outputs/
├── label_distribution.png    # Distribution des labels
├── comment_length.png        # Longueur des commentaires
├── label_correlation.png     # Co-occurrence entre labels
├── training_curves.png       # Loss et ROC-AUC par époque
├── roc_curves.png            # Courbes ROC par label
├── pr_curves.png             # Courbes Précision-Rappel
├── confusion_matrices.png    # Matrices de confusion
├── threshold_analysis.png    # Choix du seuil optimal
├── evaluation_report.json    # Rapport JSON complet
└── evaluation_report.txt     # Rapport texte lisible

checkpoints/
├── best_model.pt             # Meilleur modèle (state dict)
└── history.json              # Historique d'entraînement
```
