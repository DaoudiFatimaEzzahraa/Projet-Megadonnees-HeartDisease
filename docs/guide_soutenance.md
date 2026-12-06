# Guide de soutenance — Projet Mégadonnées

## 1. Pourquoi un CART de profondeur 2 ?

- Cette profondeur limite la complexité et garde l’arbre lisible.
- Elle a été retenue par validation croisée sur Cleveland.
- Le modèle figé utilise aussi `minInstancesPerNode=5`.

## 2. Pourquoi la PCA aide CART mais nuit à Naive Bayes ?

- Le rappel NB passe de `0,799 ± 0,115` (brut) à `0,518 ± 0,136` (PCA).
- Celui de CART passe de `0,727 ± 0,122` à `0,842 ± 0,133`.
- Les composantes mélangées conviennent moins à l’indépendance supposée par NB.

## 3. Pourquoi le modèle est-il en difficulté en Suisse ?

- Le jeu compte 123 patients, dont 93,5 % malades et seulement 8 sains.
- Le CART atteint 74,0 % d’accuracy, contre 93,5 % pour « toujours malade ».
- Le fort déséquilibre et les nombreuses valeurs manquantes limitent le transfert.

## 4. Pourquoi le seuil automatique ne change-t-il pas CART ?

- CART renvoie un petit nombre de probabilités de feuilles.
- Entre 0,30 et 0,70, aucune valeur ne franchit le seuil testé.
- C’est vrai pour ce modèle et cette plage, pas pour tous les seuils.

## 5. Quels contrôles limitent la fuite de données ?

- Le test est séparé avant l’ajustement du prétraitement.
- Les plis sont stratifiés; les étiquettes externes restent cachées jusqu’aux métriques.
- Limite : prétraitement, PCA et MI sont ajustés avant la CV interne.

## 6. Pourquoi utiliser scikit-learn avec Spark ?

- Le sujet autorise une bibliothèque externe quand MLlib ne fournit pas une méthode.
- scikit-learn calcule l’information mutuelle sur l’entraînement et l’imputation KNN.
- Le projet ne réimplémente pas ces algorithmes dans Spark.

## 7. Pourquoi y a-t-il deux modèles « finaux » ?

- NB multinomial brut gagne le benchmark Cleveland au F1 CV (`0,823`).
- CART après PCA est le modèle figé pour les données externes.
- Le candidat NB de cette chaîne est gaussien, car PCA peut être négative.

## 8. Que montre VA Long Beach ?

- Sur 200 patients, l’accuracy est 78,5 % et le rappel 91,3 %.
- La spécificité est 41,2 %; la confusion vaut `[[21, 30], [13, 136]]`.
- Les 51 patients sains expliquent le poids des faux positifs.

## 9. Que signifie un score de 100 % correct ?

- Sur le test Cleveland de 46 patients, cela voudrait dire zéro erreur.
- Cela ne garantit pas les résultats sur les futurs patients.
- Les accuracies externes vont de 74,0 % à 83,0 %.

## 10. CART est-il meilleur que NB sur les 8 patients sains suisses ?

- CART en classe 5 et NB 3 : l’écart est de deux patients.
- L’intervalle de Wilson de la spécificité CART est large : environ 31–86 %.
- Cet échantillon est trop petit pour départager les modèles.
