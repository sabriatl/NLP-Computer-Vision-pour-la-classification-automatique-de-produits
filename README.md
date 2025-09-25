# NLP & Computer Vision pour la classification automatique de produits

## Introduction
Ce projet combine le **NLP (Natural Language Processing)** et la **Computer Vision** afin de développer un système de **classification automatique de produits** à partir de leurs **descriptions textuelles** et **images**.  

L’objectif est d’explorer et de comparer plusieurs approches **classiques** et **modernes** afin d’identifier les plus efficaces pour la catégorisation de produits en e-commerce.  

![objectif](images/objectif.png)

## Techniques utilisées

**NLP**
1. **Fréquence**
   - `Bag of Words`
   - `TF-IDF`
2. **Embeddings**
   - `Word2Vec`
   - `BERT`
   - `USE (Universal Sentence Encoder)`

**Computer Vision**
1. **Features traditionnelles**
   - `SIFT (Scale-Invariant Feature Transform)` + `BoVW (Bag of Visual Words)`
2. **Deep Learning**
   - `CNN (Convolutional Neural Network)` basé sur `VGG16` (transfer learning)



## Résultats clés

**NLP — Clustering (ARI)**
| Modèle NLP       | ARI    |
|------------------|--------|
| `Bag of Words`   | 0,4877 |
| **`TF-IDF`**     | **0,6286** |
| `Word2Vec`       | 0,525  |
| `BERT`           | 0,3307 |
| `USE`            | 0,4428 |

**`TF-IDF`** reste la méthode la plus robuste côté texte.  

![cluster_tfidf](images/cluster_tfidf.png)

---

**Computer Vision — Clustering (ARI)**
| Modèle Vision         | ARI    |
|-----------------------|--------|
| `SIFT + BoVW`         | 0,0545 |
| **`VGG16 embeddings`**| **0,451** |

**`VGG16`** surpasse largement `SIFT`.  

![cluster_vgg16](images/cluster_vgg16.png)

---

**Classification supervisée (CNN basé sur `VGG16`)**
| Modèle                          | Accuracy test |
|--------------------------------|---------------|
| `CNN (sans augmentation)`      | ~0,75 |
| **`CNN (avec augmentation)`**  | **~0,81** |

L’augmentation des données améliore nettement la performance.  

![data_augmentation](images/data_augmentation.png)


## Technologies et outils
- **NLP** : `nltk`, `spaCy`, `scikit-learn`, `gensim (Word2Vec)`, `transformers (BERT)`, `sentence-transformers (USE)`  
- **Computer Vision** : `OpenCV (SIFT)`, `TensorFlow / Keras (CNN, VGG16)`  
- **Machine Learning** : `scikit-learn`, `xgboost`, `lightgbm`  
- **Visualisation** : `matplotlib`, `seaborn`, `plotly`, `umap-learn`  
- **Suivi & API** : `MLflow`, `FastAPI`  

## Méthodologie

 **1. Exploration et préparation des données**
- Analyse exploratoire sur **1 050 articles** (descriptions textuelles + images).  
- Réduction des **642 catégories initiales** en **7 méta-catégories**.  
- Nettoyage des doublons et des valeurs manquantes.  

---

**2. Prétraitement**
- **Texte** :  
  - Conversion en minuscules  
  - Suppression des mots vides (stopwords)  
  - Lemmatisation / stemming  
  - Filtrage des mots trop fréquents ou trop rares (ex. “buy”, “size”, “price”)  

- **Image** :  
  - Conversion en niveaux de gris et resize  
  - Normalisation des pixels  
  - **Data augmentation** (rotations, zoom, translations)  

---

**3. Extraction de représentations**

**NLP – Représentations textuelles**
- **Approches fréquentielles** :  
  - `Bag of Words (CountVectorizer)`  
  - `TF-IDF (Term Frequency - Inverse Document Frequency)`  

- **Approches par embeddings** :  
  - `Word2Vec` (CBOW, Skip-Gram, vecteurs de 100 dimensions)  
  - `BERT (Hugging Face)` : embeddings contextuels issus de Transformers  
  - `Universal Sentence Encoder (USE)` : vecteurs denses de phrases  

Évaluation : réduction de dimension via **PCA** et **t-SNE**, clustering par `KMeans (k=7)` avec mesure **ARI (Adjusted Rand Index)**.  
- TF-IDF a montré la meilleure séparation des catégories (**ARI ≈ 0,62**).  
- Word2Vec, BERT et USE capturent mieux la sémantique globale mais offrent une performance plus variable.  


**Computer Vision – Représentations visuelles**

- **Descripteurs locaux** :  
  - `SIFT` (Scale Invariant Feature Transform) pour extraire des points-clés invariants (échelle, rotation, luminosité).  
  - Construction d’un vocabulaire visuel (`Bag of Visual Words + KMeans`).  
  - Réduction par **PCA** et projection en **t-SNE** pour visualisation.  
  - Résultat : regroupements cohérents sur certaines catégories, mais forte ambiguïté sur les textures proches (**ARI ≈ 0,05**).  

- **Réseaux convolutifs** :  
  - `VGG16` pré-entraîné sur **ImageNet**.  
  - Extraction des embeddings visuels à partir de la couche **fc2 (4096 dimensions)**.  
  - Réduction de dimension et clustering (`KMeans`).  
  - Résultat : meilleure structuration des catégories par rapport à SIFT (**ARI ≈ 0,45**).  

---

**4. Classification supervisée**
- **Architecture basée sur VGG16** :  

![archi_vgg16](images/archi_vgg16.png)

  - Couches convolutionnelles gelées (poids pré-entraînés non modifiés).  
  - Ajout d’une tête personnalisée :  
    - `GlobalAveragePooling2D`  
    - `Dense(256, activation=ReLU)`  
    - `Dropout(0.5)`  
    - `Dense(7, activation=Softmax)`  

- **Stratégie d’entraînement** :  
  - Optimisation avec callbacks : `EarlyStopping` et `ModelCheckpoint`.  
  - 20 époques max, batch size = 32.  
  - Validation continue sur un set dédié.  

- **Résultats** :  
  - Accuracy entraînement : **≈ 0,98**  
  - Accuracy validation : **≈ 0,80**  
  - Accuracy test : **≈ 0,75** (jusqu’à **0,81 avec data augmentation**).  

La **data augmentation** a joué un rôle essentiel pour réduire le surapprentissage et améliorer la généralisation du modèle.  


## Contenu du repository

Le repository contient les éléments principaux produits pour le projet :  

- `notebook_NLP.ipynb` : analyse textuelle, vectorisation (`Bag of Words`, `TF-IDF`, `Word2Vec`, `BERT`, `USE`) et clustering des descriptions de produits. 
- `notebook_Computer_Vision.ipynb` : extraction des features visuelles, clustering et classification supervisée avec `VGG16` et `SIFT`.  
- `presentation.pdf` : support synthétique présentant les résultats clés et recommandations.  

