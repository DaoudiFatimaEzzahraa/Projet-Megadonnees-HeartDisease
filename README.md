# Projet Mégadonnées — Heart Disease Cleveland (Groupe 3)

Classification binaire de patients sains / atteints de maladie coronarienne à partir du jeu
**Heart Disease Cleveland (UCI)**. La chaîne imposée est implémentée de bout en bout avec
**Apache Spark MLlib** : imputation médiane, encodage one-hot, standardisation, PCA,
sélection par information mutuelle, puis **Naive Bayes** et **arbre de décision CART**, avec
une **baseline majoritaire**. Réglage par validation croisée stratifiée à 5 plis et jeu de test séparé.

## Résultats clés

Métriques principales : **rappel** de la classe « malade » et **F1** (un faux négatif est plus grave
qu'un faux positif en contexte médical).

| Expérience | Résultat |
|---|---|
| Modèle retenu sur le F1 de validation croisée | Naive Bayes, variables brutes |
| Test de référence (graine 42, 46 patients) | Rappel 0,762 · F1 0,821 · AUC 0,949 · Accuracy 0,848 |
| Meilleur rappel moyen (5 découpages) | CART après PCA : 0,842 ± 0,133 |
| Validation externe Hongrie (n = 294) | Accuracy 83,0 % contre 63,9 % pour la baseline |
| Validation externe Suisse (n = 123) | Accuracy 74,0 % contre 93,5 % pour la baseline (décalage de distribution) |

## Structure du dépôt

```
.
├── data/                         # Jeux de données
│   ├── heart_cleveland_upload.csv
│   ├── processed.hungarian.data
│   └── processed.switzerland.data
├── notebooks/
│   └── Projet_HeartDisease.ipynb # Notebook complet (EDA -> validation externe)
├── rapport/
│   ├── rapport_groupe3.tex       # Rapport LaTeX (bibliographie intégrée)
│   └── figures/                  # Figures du rapport (01 à 06)
├── resultats/                    # Sorties CSV (référence, multi-graines, validation externe)
└── docs/
    ├── consignes_projet.md       # Consignes du projet
    └── notes_validation.md       # Notes détaillées sur la validation externe
```

## Installation

Prérequis : **Python 3.11+**, **Java 17** (ou 21) pour Spark, et Jupyter.

```bash
pip install -r requirements.txt
```

## Exécution du notebook

```bash
jupyter notebook notebooks/Projet_HeartDisease.ipynb
```

Le notebook se replace automatiquement à la racine du dépôt s'il est lancé depuis `notebooks/`.
Les chemins sont relatifs à la racine (`data/`, `rapport/figures/`, `resultats/`). La section 8
propose une démonstration interactive (prédiction sur un patient et validation externe).

> Sur Google Colab / Databricks, installer au préalable `pyspark`, `scikit-learn` et `ipywidgets`
> puis adapter le chemin Java si nécessaire.

## Rapport

Le rapport est fourni en LaTeX : `rapport/rapport_groupe3.tex`, avec les figures dans
`rapport/figures/`. La bibliographie est générée automatiquement (bloc `filecontents`).

Compilation recommandée (Overleaf ou local) : **pdfLaTeX + BibTeX**. Sur Overleaf, importer le
contenu du dossier `rapport/` (le `.tex` et le dossier `figures/`).

## Données

- **Cleveland** : 297 patients, 13 variables explicatives + cible `condition` (0 = sain, 1 = malade).
- **Hongrie** : 294 patients, valeurs manquantes notées `?`.
- **Suisse** : 123 patients, valeurs manquantes notées `?` (jeu très déséquilibré).
- **VA Long Beach** (`processed.va.data`) : non disponible, donc non évalué.

## Auteur

Groupe 3 — Daoudi Fatima Ezzahraa.

Projet Mégadonnées, année universitaire 2026–2027.
