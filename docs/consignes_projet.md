# **Projets MEGADONNEES** 

Répartition des 40 groupes : datasets et algorithmes 

### KHOURDIFI YOUNESS et BENZALA NOUTAILA 

### 9 novembre 2026 

Chaque groupe reçoit un dataset unique et une chaîne imposée : prétraitement _→_ extraction _→_ sélection de caractéristiques _→_ classification. Les 40 datasets sont téléchargeables sur Kaggle (lien sur le nom du dataset dans les tableaux). 

## **Consignes communes** 

Pipeline à suivre par tous les groupes : 

1. **Analyse exploratoire (EDA)** : dimensions, types, valeurs manquantes, distribution des classes, corrélations. 

2. **Prétraitement** : appliquer les techniques indiquées pour le groupe ; ajuster (fit) uniquement sur le train, via un `Pipeline` Spark ML, pour éviter la fuite de données. 

3. **Extraction de caractéristiques** : la ou les méthodes indiquées. 

4. **Sélection de caractéristiques** : la méthode indiquée ; comparer toutes les variables vs le sous-ensemble retenu. 

5. **Classification** : les algorithmes indiqués + une baseline (prédiction de la classe majoritaire), hyperparamètres réglés par `CrossValidator` + `ParamGridBuilder` (Spark ML). 

6. **Évaluation** : validation croisée stratifiée (5 folds) + jeu de test séparé ; matrice de confusion, accuracy, précision, rappel, F1, et la métrique principale du groupe. 

7. **Discussion** : effet de chaque étape sur la performance (tableau comparatif), limites, pistes d’amélioration. 

### **Outil imposé : Apache Spark MLlib (PySpark)** 

Chaque groupe construit son pipeline avec l’API `pyspark.ml` sur un DataFrame Spark (Google Colab ou Databricks Community Edition suffisent). Correspondances utiles : 

- **Prétraitement** : `Imputer` , `StringIndexer` , `OneHotEncoder` , `StandardScaler` , `MinMaxScaler` , `Bucketizer` , `VectorAssembler` 

- **Texte** : `Tokenizer` / `RegexTokenizer` , `StopWordsRemover` , `NGram` , `HashingTF` / `CountVectorizer` + `IDF` , `Word2Vec` , `LDA` 

- **Extraction / sélection** : `PCA` , `PolynomialExpansion` , `ChiSqSelector` / `UnivariateFeatureSelector` , `VarianceThresholdSelector` , `featureImportances` des modèles à arbres 

- **Classification** : `LogisticRegression` , `DecisionTreeClassifier` , `RandomForestClassifier` , `GBTClassifier` , `LinearSVC` (binaire ; `OneVsRest` en multiclasse), `NaiveBayes` , `MultilayerPerceptronClassifier` 

- **Évaluation** : `BinaryClassificationEvaluator` , `MulticlassClassificationEvaluator` 

Ce qui n’existe pas dans MLlib (KNN, SMOTE, Boruta, RFE, mRMR, ReliefF, GA/PSO, LDA de Fisher, XGBoost/LightGBM/CatBoost, CNN/LSTM, HOG/LBP, MFCC) : l’implémenter en PySpark (UDF, `mapInPandas` ) ou utiliser une bibliothèque externe (scikit-learn, imbalanced-learn, librosa, PyTorch/TensorFlow, SynapseML pour LightGBM), puis réinjecter les features dans le DataFrame Spark. Justifier ce choix dans le rapport. Pour les groupes images et audio, extraire les features hors de Spark, puis faire sélection et classification dans Spark ; le réseau profond peut rester en PyTorch/TensorFlow, en comparaison. 

### **Livrables** 

Un notebook Python, un **rapport de 8 à 10 pages rédigé en L**<sup>**A**</sup> **TEX** (Overleaf conseillé ; rendre les sources `.tex` + le PDF compilé) et une présentation de 10 minutes. Structure attendue du rapport : introduction, description du dataset, méthodologie (prétraitement, extraction, sélection, classification), résultats (tableaux et figures), discussion, conclusion, bibliographie BibTEX. 

1 

**Groupes 1–14 : données tabulaires** 

|**Gr.**|**Dataset (lien Kaggle, taille)**|**Tâche**|**Prétraitement**|**Extraction**|**Sélection**|**Classification**|**Métrique**<br>**principale**|
|---|---|---|---|---|---|---|---|
|1|Breast Cancer Wisconsin Diag-<br>nostic (569 _×_ 30)|Tumeur bénigne /<br>maligne|Standardisation, détection<br>des outliers (IQR)|PCA|ANOVA F-test (SelectK-<br>Best)|SVM (RBF), Régression<br>logistique|Rappel, AUC|
|2|Pima Indians Diabetes (768 _×_<br>8)|Diabète oui / non|Zéros _→_NaN puis imputa-<br>tion médiane, standardisa-<br>tion|Variables polynomiales<br>(degré 2)|RFE (avec régression logis-<br>tique)|KNN, Random Forest|F1, AUC|
|3|Heart Disease Cleveland UCI<br>(297 _×_ 13)|Maladie cardiaque<br>oui / non|Imputation, one-hot des<br>variables catégorielles,<br>standardisation|PCA|Information mutuelle|Naive Bayes, Arbre de<br>décision (CART)|Rappel, F1|
|4|Red Wine Quality (1 599 _×_ 11)|Bon vin (note _≥_7)<br>/ autre|Binarisation de la cible,<br>standardisation, SMOTE|PCA|Lasso (L1, SelectFromMo-<br>del)|Gradient Boosting, SVM|F1, AUC|
|5|Titanic (891 _×_ 12)|Survie|Imputation (âge, embar-<br>quement), encodage|Feature engineering : titre,<br>taille de famille, cabine<br>connue|Importance Random Fo-<br>rest|Régression logistique, Ran-<br>dom Forest|Accuracy, F1|
|6|Adult Census Income (32 561 _×_<br>14)|Revenu _>_ 50K|Gestion des « ? », one-hot,<br>standardisation|Discrétisation (binning) de<br>l’âge et des heures|_χ_<sup>2</sup>|XGBoost, Régression logis-<br>tique|F1, AUC|
|7|UCI Bank Marketing (45 211 _×_<br>16)|Souscription dépôt<br>à terme|Suppression de `duration`<br>(fuite), encodage,<br>class_weight|Target encoding|Boruta|LightGBM, Random Fo-<br>rest|PR-AUC, F1|
|8|Credit Card Fraud (284 807 _×_<br>30)|Fraude / normal|Standardisation de<br>Amount et Time, sous-<br>échantillonnage + SMOTE|Autoencodeur (erreur de<br>reconstruction comme<br>variable)|Information mutuelle|XGBoost, Isolation Forest|PR-AUC, rap-<br>pel|
|9|Telco Customer Churn (7 043 _×_<br>20)|Désabonnement|Conversion de Total-<br>Charges, one-hot, stan-<br>dardisation|Tranches d’ancienneté,<br>ratio charges / ancienneté|RFE avec validation croi-<br>sée (RFECV)|CatBoost, Régression lo-<br>gistique|F1, AUC|
|10|Statlog German Credit (1 000<br>_×_ 20)|Bon / mauvais<br>payeur|Encodage, standardisation,<br>matrice de coût|ACP sur variables enco-<br>dées (ou FAMD)|Algorithme génétique<br>(wrapper)|SVM, Random Forest|Coût total, F1|
|11|Mushroom Classification (8 124<br>_×_ 22 catégorielles)|Comestible / véné-<br>neux|Traitement des « ? »<br>(stalk-root), one-hot|Analyse des correspon-<br>dances multiples (ACM)|_χ_<sup>2</sup>|Arbre de décision (entro-<br>pie), Naive Bayes catégo-<br>riel|Accuracy, rap-<br>pel|
|12|Student Performance (649 _×_<br>33)|Réussite (G3 _≥_10)<br>/ échec|Encodage, binarisation de<br>G3, retrait de G1 et G2<br>(expérience fuite)|PCA|Sélection séquentielle<br>avant (SFS)|Random Forest, SVM|F1|
|13|Dry Bean (13 611 _×_ 16, 7<br>classes)|Variété de haricot|Standardisation, outliers|PCA vs LDA|ANOVA F-test|SVM, KNN, MLP|F1 macro|
|14|Letter Recognition (20 000 _×_<br>16, 26 classes)|Lettre A–Z|Standardisation|LDA|Variance threshold + RFE|KNN, Random Forest|Accuracy, F1<br>macro|



#### **Groupes 15–22 : images** 

|**Gr.**|**Dataset (lien Kaggle, taille)**|**Tâche**|**Prétraitement**|**Extraction**|**Sélection**|**Classification**|**Métrique**<br>**principale**|
|---|---|---|---|---|---|---|---|
|15|MNIST in CSV (70 000 images<br>28_×_28, 10 classes)|Chiffres manuscrits|Normalisation [0,1], apla-<br>tissement|HOG vs PCA|Variance threshold|SVM, CNN type LeNet-5|Accuracy|
|16|Fashion-MNIST (70 000 images<br>28_×_28, 10 classes)|Articles de mode|Normalisation, augmenta-<br>tion (flip, rotation)|HOG + LBP vs features<br>CNN|ANOVA F-test|Random Forest, CNN|Accuracy, F1<br>macro|
|17|CIFAR-10 (60 000 images<br>32_×_32, 10 classes)|Objets naturels|Normalisation par canal,<br>augmentation|Transfer learning : features<br>ResNet-18 pré-entraîné|PCA + L1 (SelectFrom-<br>Model)|SVM linéaire sur features,<br>ResNet-18 fine-tuné|Accuracy|
|18|Olivetti Faces (400 images, 40<br>personnes)|Reconnaissance<br>faciale|Normalisation, égalisation<br>d’histogramme|Eigenfaces (PCA), LBP|Fisherfaces (LDA)|KNN, SVM|Accuracy|
|19|Chest X-Ray Images (Pneumo-<br>nia) (5 863 images)|Pneumonie / nor-<br>mal|Redimensionnement<br>224_×_224, CLAHE, aug-<br>mentation, pondération<br>des classes|Texture GLCM vs features<br>DenseNet-121|mRMR|SVM, CNN fine-tuné|Rappel, AUC|
|20|Retinal OCT Images – Ker-<br>many 2018 (84 495 images,<br>4 classes ; sous-ensemble<br>conseillé)|CNV, DME, Dru-<br>sen, Normal|Redimensionnement, dé-<br>bruitage (filtre médian),<br>augmentation|Features EfficientNet-B0|PCA|Régression logistique sur<br>features, EfficientNet fine-<br>tuné|F1 macro|
|21|Skin Cancer MNIST:<br>HAM10000 (10 015 images, 7<br>classes)|Lésions cutanées|Suppression des poils<br>(DullRazor), redimen-<br>sionnement, rééquilibrage|Histogrammes couleur<br>+ LBP, features Mobile-<br>NetV2|ReliefF|Random Forest, CNN|F1 macro,<br>rappel par<br>classe|
|22|Brain Tumor MRI (7 200<br>images, 4 classes)|Gliome, ménin-<br>giome, hypophyse,<br>sain|Recadrage du crâne, redi-<br>mensionnement, normali-<br>sation|GLCM + filtres de Gabor,<br>features VGG16|Algorithme génétique ou<br>PSO|SVM, CNN|Accuracy, F1<br>macro|



#### **Groupes 23–29 : texte / NLP** 

|**Gr.**|**Dataset (lien Kaggle, taille)**|**Tâche**|**Prétraitement**|**Extraction**|**Sélection**|**Classification**|**Métrique**<br>**principale**|
|---|---|---|---|---|---|---|---|
|23|SMS Spam Collection (5 574|Spam / ham|Minuscules, tokenisation,|Bag-of-Words, TF-IDF|_χ_<sup>2</sup>|Naive Bayes multinomial,|Précision, F1|
||SMS)||stopwords, stemming|||SVM linéaire||
|24|IMDB Dataset of 50K Movie<br>Reviews (50 000 critiques)|Sentiment positif /<br>négatif|Nettoyage HTML, lemma-<br>tisation|TF-IDF (n-grammes 1–2),<br>Word2Vec|_χ_<sup>2 </sup>vs L1|Régression logistique,<br>LSTM|Accuracy, F1|
|25|20 Newsgroups (18 828 mes-<br>sages, 20 classes)|Thème du message|Suppression en-têtes /<br>signatures / citations|TF-IDF + LSA (Trunca-<br>tedSVD)|Information mutuelle|Complement Naive Bayes,<br>SGD (SVM linéaire)|F1 macro|
|26|Twitter US Airline Sentiment|Sentiment négatif /|Mentions, URL, hashtags,|TF-IDF, embeddings|_χ_<sup>2</sup>|Régression logistique, BiL-|F1 macro|
||(14 640 tweets, 3 classes)|neutre / positif|emojis _→_texte|GloVe||STM||



|**Gr.**|**Dataset (lien Kaggle, taille)**|**Tâche**|**Prétraitement**|**Extraction**|**Sélection**|**Classification**|**Métrique**<br>**principale**|
|---|---|---|---|---|---|---|---|
|27|Arabic Sentiment Twitter Cor-<br>pus (_∼_58 000 tweets, 2 classes)|Sentiment en arabe<br>(positif / négatif)|Normalisation arabe (alef,<br>ta marbouta), suppression<br>des diacritiques, stemming<br>ISRI|TF-IDF n-grammes de<br>caractères, embeddings<br>AraBERT|_χ_<sup>2</sup>|SVM linéaire, Naive Bayes|F1|
|28|Fake and Real News (ISOT)<br>(44 898 articles)|Vraie / fausse in-<br>formation|Nettoyage, retrait des in-<br>dices de source (ex. « Reu-<br>ters ») pour éviter la fuite|TF-IDF, Doc2Vec|Gain d’information|Passive Aggressive, Ran-<br>dom Forest|F1|
|29|BBC News Archive (2 225 ar-<br>ticles, 5 classes)|Catégorie d’article|Tokenisation, stopwords,<br>lemmatisation|TF-IDF + thèmes LDA<br>(Latent Dirichlet Alloca-<br>tion)|Variance threshold + _χ_<sup>2</sup>|KNN, Naive Bayes|Accuracy, F1<br>macro|



#### **Groupes 30–35 : signaux, audio, capteurs** 

|**Gr.**|**Dataset (lien Kaggle, taille)**|**Tâche**|**Prétraitement**|**Extraction**|**Sélection**|**Classification**|**Métrique**<br>**principale**|
|---|---|---|---|---|---|---|---|
|30|Human Activity Recognition<br>with Smartphones (10 299 _×_<br>561, 6 classes)|Activité (marcher,<br>s’asseoir. . .)|Standardisation, décou-<br>page train/test par sujet|Variables fournies + statis-<br>tiques sur signaux bruts|Filtre de corrélation +<br>RFE|SVM, Random Forest|F1 macro|
|31|ESC-50 (2 000 clips de 5 s, 50<br>classes)|Sons environne-<br>mentaux|Rééchantillonnage, norma-<br>lisation, suppression des<br>silences|MFCC, mel-<br>spectrogrammes|ANOVA F-test|SVM, CNN 2D sur spec-<br>trogrammes|Accuracy|
|32|GTZAN Music Genre (1 000<br>extraits, 10 genres)|Genre musical|Découpage en segments de<br>3 s, normalisation|MFCC, chroma, centroïde<br>spectral, ZCR (librosa)|Importance Random Fo-<br>rest|KNN, XGBoost|Accuracy, F1<br>macro|
|33|RAVDESS Emotional Speech<br>Audio (1 440 fichiers, 8 émo-<br>tions)|Émotion dans la<br>voix|Augmentation (bruit, pitch<br>shift), normalisation|MFCC, chroma, ZCR,<br>énergie RMS|Information mutuelle|SVM, CNN 1D|F1 macro|
|34|Epileptic Seizure Recognition<br>(11 500 _×_ 178)|Crise épileptique /<br>non|Filtrage passe-bande, nor-<br>malisation|Ondelettes discrètes<br>(DWT) + statistiques<br>(énergie, entropie)|mRMR|SVM, Random Forest|Rappel, F1|
|35|ECG Heartbeat Categorization<br>(MIT-BIH) (_∼_109 000 batte-<br>ments _×_ 187, 5 classes)|Type de battement<br>cardiaque|Débruitage, rééquilibrage<br>des classes|Coefficients d’ondelettes,<br>statistiques temporelles|ReliefF|Random Forest, CNN 1D|F1 macro|



**Groupes 36–40 : cybersécurité, santé et grands volumes** 

|**Gr.**|**Dataset (lien Kaggle, taille)**|**Tâche**|**Prétraitement**|**Extraction**|**Sélection**|**Classification**|**Métrique**<br>**principale**|
|---|---|---|---|---|---|---|---|
|36|NSL-KDD (_∼_148 000<br>connexions _×_ 41)|Intrusion réseau<br>(normal / attaque)|Encodage protocol, ser-<br>vice, flag ; normalisation<br>min-max|Autoencodeur (couche<br>latente)|Gain d’information + CFS<br>(Correlation-based Feature<br>Selection)|Arbre de décision, Ran-<br>dom Forest|F1, taux de<br>fausses alertes|
|37|CIC-IDS2017 (sous-ensemble<br>d’une journée, _∼_78 variables)|Type d’attaque<br>réseau|Nettoyage inf/NaN, dou-<br>blons, échantillonnage<br>stratifié|PCA|Corrélation de Pearson +<br>importance des variables|LightGBM, MLP|F1 macro|
|38|Phishing Website Detector<br>(11 054 _×_ 30)|Site de phishing /<br>légitime|Vérification de l’encodage<br>_−_1_/_0_/_1, doublons|Interactions entre variables<br>URL|PSO (essaim particulaire,<br>wrapper)|Random Forest, SVM,<br>ANN|F1, rappel|
|39|Parkinson’s Disease – Oxford<br>voice (195 _×_ 22)|Parkinson / sain|Standardisation, décou-<br>page par patient (éviter la<br>fuite)|PCA|Boruta vs ReliefF|SVM, KNN|Rappel, F1|
|40|Forest Cover Type (581 012 _×_<br>54, 7 classes)|Type de couverture<br>forestière|Standardisation des 10<br>variables continues, échan-<br>tillonnage|Distance euclidienne à<br>l’hydrologie, interactions<br>d’altitude|Importance Extra-Trees<br>(embedded)|Random Forest,<br>LightGBM, KNN|Accuracy, F1<br>macro|



