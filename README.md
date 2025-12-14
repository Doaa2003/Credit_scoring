# TP Credit Scoring - Machine Learning & API

**Réalisé par :**
- ALLAM Nina
- SAMADI Doaa
- MOHAMAD Siyaman


##  Structure du projet

- **`Aprentissage.ipynb`** : Notebook principal avec exploration, feature engineering, comparaison de modèles et génération des pipelines.

- **`utils.py`** : Fonctions utilitaires pour le pré-traitement, l'évaluation des modèles et les commentaires d'interprétation.

- **`api.py`** : API REST (FastAPI) exposant le modèle pour des prédictions en temps réel.

- **Pipelines générés** :
  - `pipeline.pkl` : Modèle issu de l'approche Train/Test (Q7-Q8).
  - `pipeline_cv.pkl` : Modèle issu de l'approche Validation Croisée (Q10).

##  Détails du Notebook

### Partie I (Q1-Q8) : Exploration et optimisation d'un modèle MLP

- **Q2-Q4** : Utilisation de la **même fonction d'entraînement** (`run_classifiers_train_test`) en faisant varier les données d'entrée :
  - Q2 : Données **brutes** (X_train, X_test)
  - Q3 : Données **normalisées** (X_train_scaled, X_test_scaled)
  - Q4 : Données **normalisées + ACP** (X_train_pca, X_test_pca)
  - **Conclusion** : Le **MLP normalisé SANS ACP** donne les meilleurs résultats → stratégie retenue pour la suite.

- **Q5** : Sélection des variables avec le code fourni dans le PDF :
  - Calcul de l'importance des features avec Random Forest.
  - Courbe de performance en fonction du nombre de variables.
  - **Résultat** : **9 meilleures variables** identifiées (ajustement +1 car les indices vont de 0 à 12).

- **Q6** : Tuning spécifique du MLP avec **GridSearchCV** (cv=5) :
  - Étant donné qu'on utilise déjà des architectures à 2 couches cachées, on teste plusieurs **variations** de cette structure.
  - Exploration de différentes combinaisons de neurones par couche.
  - **Résultat** : Meilleure architecture identifiée et retenue.

- **Q7** : Création du pipeline avec le code fourni par le prof (adapté) :
  - Pipeline avec **StandardScaler** → **RFE** (sélection de features) → **MLP** (meilleurs paramètres).
  - Implémentation de deux versions : **avec PCA (n=3)** et **sans PCA**.
  - Intégration des meilleurs paramètres MLP trouvés en Q6.

- **Q8** : Orchestration complète avec la fonction `pipeline_generation_train_test_split` :
  - Appel successif de toutes les fonctions précédentes (Q2 → Q7).
  - Comparaison automatique et choix du meilleur modèle → **MLP retenu**.
  - **Génération et sauvegarde** du fichier `pipeline.pkl`.

- **Q9** : Test de l'API FastAPI via l'interface Swagger (`/docs`) :
  - Lancement du serveur (voir section "Lancement de l'API" ci-dessous).
  - Envoi de requêtes de test avec différents profils clients.
  - **Captures d'écran incluses** : requêtes envoyées ET résultats obtenus.

- **Q10** : Validation croisée approfondie avec fonction tune générique :
  - Création d'une **fonction tune générique** capable d'optimiser n'importe quel modèle (pas seulement MLP).
  - ⚠️ **Attention** : Cette fonction prend entre **10 et 25 minutes** à s'exécuter (selon la machine).
  - Comparaison de **9 modèles** différents avec **validation croisée 10-fold** sur 3 configurations :
    - Données brutes
    - Données normalisées
    - Données normalisées + ACP
  - Modèles testés : CART, ID3, DecisionStump, MLP, KNN, RandomForest, Bagging, AdaBoost, XGBoost
  - Calcul des métriques : Accuracy, AUC, Score personnalisé (Acc+Prec)/2.
  - **Résultat** : **AdaBoost avec normalisation + ACP** est le meilleur (Score ≈ **0.8114**, AUC ≈ **0.83**).
  - **Génération** du fichier `pipeline_cv.pkl` avec le meilleur modèle.

### Partie II : Traitement de données hétérogènes

- **Partie 2 Q1-Q2** : Données avec variables numériques ET catégorielles + valeurs manquantes :
  - **Préparation des données** :
    - Imputation des valeurs manquantes ('?') : `mean` pour numériques, `most_frequent` pour catégorielles.
    - Encodage **OneHot** des variables catégorielles.
    - Normalisation des variables numériques.
  - Test des 9 modèles sur ces données préparées avec la fonction `run_classifier_cv` de la question 10.
  - **Résultat final** : AdaBoost atteint une AUC de **0.8755** sur l'ensemble des 15 variables.


##  Lancement de l'API (sur Anaconda - Windows)

1. **Installer les dépendances :**
   ```bash
   pip install fastapi uvicorn
   ```

2. **Démarrer le serveur :**
   ```bash
   cd <dossier-du-tp>
   uvicorn api:app --reload
   ```

3. **Accéder à l'interface Swagger :**
   - Ouvrir le navigateur : **http://127.0.0.1:8000/docs**
   - Tester la route `/predict/` en fournissant les features d'un client.
   - Le modèle retourne la prédiction (0 = mauvais client, 1 = bon client).

