# Projet Mégadonnées — Heart Disease Cleveland (Groupe 3)

Classification binaire sur le jeu Cleveland de l’UCI. Le notebook compare Naive Bayes et CART sur les représentations brutes, standardisées, PCA et PCA + information mutuelle, avec une baseline majoritaire, une validation croisée stratifiée à 5 plis et un jeu de test séparé.

Le meilleur F1 de validation croisée du benchmark Cleveland est celui de Naive Bayes multinomial sur les variables brutes (0,823). Le modèle figé pour la validation externe est un CART après PCA. Les résultats externes sont enregistrés dans `resultats/resultats_validation_externe.csv`.

## Structure du dépôt

```text
data/                         Jeux Cleveland, Hongrie, Suisse et VA Long Beach
notebooks/Projet_HeartDisease.ipynb
rapport/rapport_groupe3.tex   Source LaTeX et figures dans rapport/figures/
resultats/                    CSV de référence, multi-graines et validation externe
scripts/check_report_tables.py Vérifie les tableaux du rapport contre les CSV
docs/                          Consignes, notes et guide de soutenance
```

Les figures du rapport sont des PNG dans `rapport/figures/`. Les mesures numériques sont dans `resultats/*.csv`.

## Installation

Prérequis : Python 3.11, Java 17 et Jupyter. Configurer `JAVA_HOME` vers le JDK 17, puis installer les versions utilisées par le projet :

```bash
pip install -r requirements.txt
```

## Exécuter le notebook

Ouvrir `notebooks/Projet_HeartDisease.ipynb` dans Jupyter et exécuter les cellules dans l’ordre, après un redémarrage du noyau. Le notebook part de la racine du dépôt, ou s’y replace automatiquement s’il est lancé depuis `notebooks/`.

Le parcours suit l’EDA, le prétraitement, la PCA, l’information mutuelle, le benchmark, l’évaluation et la robustesse multi-graines, puis la démonstration d’évaluation externe. La cellule multi-graines reprend `resultats/resultats_par_seed.csv` et ne recalcule que les graines absentes.

## Démonstration d’import en direct

Dans la section **8.3b**, téléverser un fichier CSV ou `.data` avec le bouton d’import, ou choisir un fichier local. Les sections **8.4–8.6** présentent les colonnes retenues, les prédictions, les métriques et la comparaison CART / Naive Bayes quand les étiquettes sont disponibles. La section **8.8** montre aussi la prédiction pour des patients saisis manuellement.

## Mémoire limitée

Sur un ordinateur avec peu de mémoire, le notebook configure Spark avec 2 Go pour le driver, un seul worker local, quatre partitions de mélange et une exécution séquentielle du `CrossValidator`. N’exécuter qu’un seul noyau Spark à la fois et arrêter le noyau à la fin de la session.

## Rapport

La source LaTeX est `rapport/rapport_groupe3.tex`, avec les figures dans `rapport/figures/`. Compiler avec pdfLaTeX et BibTeX (Overleaf ou installation LaTeX locale). Le dépôt ne contient pas de PDF compilé actuellement.

## Jeux de données

- **Cleveland** : 297 patients, 13 variables explicatives et cible `condition` (0 = sain, 1 = malade).
- **Hongrie** : 294 patients, valeurs manquantes notées `?`.
- **Suisse** : 123 patients, jeu très déséquilibré et incomplet.
- **VA Long Beach** : 200 étiquettes valides dans `data/processed.va.data`; une validation externe avec le processus figé est enregistrée dans les résultats.

Projet Mégadonnées, année universitaire 2026–2027.
