# Notes de validation externe — Heart Disease (Groupe 3)

## Données
- **Cleveland** (`data/heart_cleveland_upload.csv`) : 297 patients, 13 variables + `condition`. Découpage : **251 train / 46 test**.
- **Hongrie** (`data/processed.hungarian.data`) : 294 patients.
- **Suisse** (`data/processed.switzerland.data`) : 123 patients.
- **VA Long Beach** (`data/processed.va.data`) : **fichier absent**, non évalué.

## Protocole (sans fuite de label)
1. La cible externe est **retirée avant** tout traitement et toute prédiction ; elle n'est ré-jointe qu'après, pour les métriques.
2. Seuls les **taux de valeurs manquantes des features** du fichier externe servent à choisir la politique d'imputation (médiane, KNN, ou suppression des colonnes manquantes à 50/80/95 %).
3. Le **modèle et le seuil** sont figés uniquement sur la **CV Cleveland** (5 plis) : `CART (PCA)`, `maxDepth=2`, `minInstancesPerNode=5`, seuil Cleveland = 0.30 (seuil externe réévalué par la CV masquée = 0.44).
4. Aucune étiquette externe n'a servi au choix du modèle, du seuil ou de la politique.

## Modèle figé
- Pipeline Spark imposé : imputation → one-hot → standardisation → PCA (90 % de variance) → information mutuelle → **CART**.
- Modèle retenu sur le F1 de CV Cleveland : **CART (PCA)** ; 10 probabilités OOF distinctes (le réglage fin du seuil est donc sans effet pour l'arbre).
- La politique d'imputation est choisie par une **CV masquée rapide** (surrogate sklearn de la même chaîne) ; le **modèle final reste la chaîne Spark**.

## Résultats réels (cible retirée avant prédiction)

| Dataset | n | % malades | Variables | Politique | Seuil | Accuracy | Bal. acc. | Rappel | Spécificité | Précision | F1 | AUC | Baseline majoritaire |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hongrie | 294 | 36.1 % | 10/13 | drop_0.5 | 0.44 | **83.0 %** | 79.3 % | 66.0 % | 92.6 % | 83.3 % | 0.737 | 0.813 | 63.9 % |
| Suisse | 123 | 93.5 % | 11/13 | drop_0.8 | 0.44 | **74.0 %** | 68.6 % | 74.8 % | 62.5 % | 96.6 % | 0.843 | 0.686 | 93.5 % |

Matrices de confusion (seuil CV) :
- Hongrie : `[[174, 14], [36, 70]]` (VN, FP, FN, VP).
- Suisse : `[[5, 3], [29, 86]]`.

## Interprétation honnête
- **Hongrie** : le modèle **bat la baseline majoritaire** (83.0 % vs 63.9 %), avec une bonne spécificité (92.6 %) mais un rappel modéré (66.0 %).
- **Suisse** : le modèle **ne bat pas la baseline majoritaire** (74.0 % vs 93.5 %), car 93.5 % des patients sont malades. Le rappel est correct (74.8 %) mais la spécificité est faible (62.5 %).
- Les résultats suisses illustrent un **décalage de distribution** et un fort déséquilibre de classes ; ils ne doivent pas être présentés comme une réussite.

## Limites
- **VA Long Beach absent** : impossible de fournir un test final totalement vierge.
- Les jeux Hongrie/Suisse ont été **inspectés par l'agent précédent** (labels visibles) ; le design actuel n'a pas été réglé sur ces labels, mais ces résultats restent **exploratoires**, pas un test aveugle pristine.
- Le test Cleveland ne contient que **46 patients**.
- La politique d'imputation est choisie par un surrogate sklearn rapide (même chaîne, même masquage) pour des raisons de temps ; le modèle final et les métriques sont calculés par la chaîne **Spark**.

## Reproductibilité
- Notebook : `notebooks/Projet_HeartDisease.ipynb`, **section 8** (validation externe et démonstration), outputs enregistrés sans erreur. Le notebook se replace automatiquement à la racine du dépôt s'il est lancé depuis `notebooks/`.
- Sorties : `resultats/resultats_validation_externe.csv`, `rapport/figures/06_validation_comparaison.png`, `resultats/validation_original.csv`, `resultats/validation_test_sans_cible.csv`.
- Certaines cellules des sections précédentes ont conservé leurs outputs d'origine pour des raisons de temps ; les variables de base ont été revérifiées et la section 8 a été ré-exécutée intégralement.
