import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    accuracy_score,
    roc_curve,
    auc,
    make_scorer
) 

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

# Classe positive (1 = client fiable)
POSITIVE_CLASS = 1

# ---------------------------------------------------------------------------
# Dictionnaire des modèles utilisés
# ---------------------------------------------------------------------------
models = {
    "DecisionTree": DecisionTreeClassifier(random_state=1),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "MLP": MLPClassifier(hidden_layer_sizes=(40, 20), max_iter=500, random_state=1),
}

best_model = models["KNN"]

# ---------------------------------------------------------------------------
# Évaluation d'un classifieur (matrice de confusion, métriques, ROC, score final)
# ---------------------------------------------------------------------------
def evaluate_classifier(name, clf, X_train, X_test, y_train, y_test, positive=1):
    """
    Entraîne un classifieur et affiche :
    - matrice de confusion
    - accuracy, précision, rappel
    - courbe ROC + AUC

    Renvoie un score final = (accuracy + critère métier) / 2.
    Ici, le critère métier choisi est le rappel de la classe positive.
    """
    # Apprentissage sur le jeu d'entraînement
    clf.fit(X_train, y_train)

    # Prédictions sur le jeu de test
    y_pred = clf.predict(X_test)

    # Matrice de confusion (0 = négatif, positive = classe 1)
    cm = confusion_matrix(y_test, y_pred, labels=[0, positive])

    # Métriques globales
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=positive, zero_division=0)
    rec = recall_score(y_test, y_pred, pos_label=positive, zero_division=0)

    # Critère métier choisi : ici, rappel 
    meilleur_critere = rec   # mettre prec / rec
    score_final = (acc + meilleur_critere) / 2

    print(f"\n=== {name} ===")
    print("Matrice de confusion (vrais en lignes, prédits en colonnes) [0, 1]:")
    print(cm)
    print(f"Accuracy : {acc:.4f}")
    print(f"Précision (classe {positive}) : {prec:.4f}")
    print(f"Rappel    (classe {positive}) : {rec:.4f}")
    print(f"Score final ((accuracy + meilleur critère)/2) : {score_final:.4f}")

    # Scores pour la courbe ROC
    y_score = clf.predict_proba(X_test)[:, 1]

    # Courbe ROC + AUC
    fpr, tpr, _ = roc_curve(y_test, y_score, pos_label=positive)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("FPR (1 - spécificité)")
    plt.ylabel("TPR (rappel)")
    plt.title(f"Courbe ROC - {name}")
    plt.legend()
    plt.grid(True)
    plt.show()

    return score_final


# ---------------------------------------------------------------------------
# Lancer tous les classifieurs et choisir le meilleur selon le score final
# ---------------------------------------------------------------------------
def run_classifiers_train_test(models, X_train, X_test, y_train, y_test, positive=1):
    """
    Applique evaluate_classifier à chaque modèle du dictionnaire,
    compare les scores finaux, affiche le meilleur modèle et le renvoie.
    """
    best_score = -1
    best_name = None
    best_model = None

    for name, clf in models.items():
        score = evaluate_classifier(
            name, clf, X_train, X_test, y_train, y_test, positive=positive
        )
        if score > best_score:
            best_score = score
            best_name = name
            best_model = clf

    print(f"\n>>> Meilleur modèle : {best_name} avec score final = {best_score:.4f}")
    return best_model


# ---------------------------------------------------------------------------
# Q3 : Normalisation des données (StandardScaler)
# ---------------------------------------------------------------------------
def prepare_data_with_scaling(X_train, X_test):
    """
    Applique une normalisation (centrage-réduction) sur X_train et X_test.

    Méthodologie correcte :
    - fit sur X_train uniquement
    - transform sur X_train et X_test avec le même scaler
    """
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    scaler.fit(X_train)              # apprend la moyenne et l'écart-type sur le train

    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled


# ---------------------------------------------------------------------------
# Q4 : ACP + concaténation des 3 premières composantes
# ---------------------------------------------------------------------------
def add_pca_components(X_train_scaled, X_test_scaled, n_components=3):
    """
    Calcule une ACP sur les données normalisées (train uniquement),
    extrait les n_components premières composantes principales, puis
    les concatène aux données normalisées d'origine.

    Entrées :
    - X_train_scaled : données d'entraînement normalisées
    - X_test_scaled  : données de test normalisées
    - n_components   : nombre de composantes principales gardées (par défaut 3)

    Sorties :
    - X_train_new : [X_train_scaled | composantes ACP train]
    - X_test_new  : [X_test_scaled  | composantes ACP test]
    """
    from sklearn.decomposition import PCA

    # ACP ajustée uniquement sur le train
    pca = PCA(n_components=n_components)
    pca.fit(X_train_scaled)

    # Projection des données dans l'espace des composantes principales
    X_train_pca = pca.transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    # Concaténation : anciennes features normalisées + nouvelles features ACP
    X_train_new = np.hstack([X_train_scaled, X_train_pca])
    X_test_new = np.hstack([X_test_scaled, X_test_pca])

    return X_train_new, X_test_new


# ---------------------------------------------------------------------------
# Q5 : Sélection de variables
# ---------------------------------------------------------------------------
from sklearn.ensemble import RandomForestClassifier

def feature_importance_rf(X_train, y_train, feature_names):
    """
    Calcule et affiche l'importance des variables avec une Random Forest.
    Retourne les indices des variables triées par importance décroissante.
    """

    # On convertit les noms de colonnes en array numpy pour pouvoir indexer avec sorted_idx
    feature_names = np.array(feature_names)

    # Random Forest avec beaucoup d'arbres pour stabiliser les importances
    clf = RandomForestClassifier(n_estimators=1000, random_state=1)
    clf.fit(X_train, y_train)

    importances = clf.feature_importances_
    std = np.std([tree.feature_importances_ for tree in clf.estimators_], axis=0)

    sorted_idx = np.argsort(importances)[::-1]

    print("Variables triées par importance décroissante :")
    print(feature_names[sorted_idx])

    # Affichage en barres horizontales
    padding = np.arange(X_train.size/len(X_train)) + 0.5
    plt.figure(figsize=(6, 8))
    plt.barh(padding, importances[sorted_idx], xerr=std[sorted_idx], align="center")
    plt.yticks(padding, feature_names[sorted_idx])
    plt.xlabel("Relative Importance")
    plt.title("Variable Importance")
    plt.show()

    return sorted_idx, importances, std

def feature_selection_curve(best_clf, X_train, X_test, y_train, y_test, sorted_idx):
    """
    Teste la performance du meilleur algorithme en utilisant
    un nombre croissant de variables (selon l'ordre d'importance RF).

    Affiche l'évolution de l'accuracy en fonction du nombre de variables.
    Retourne le vecteur des scores.
    """
    scores = np.zeros( X_train.shape[1])

    for f in np.arange(0,X_train.shape[1]):
        X1_f = X_train[:, sorted_idx[: f + 1]]
        X2_f = X_test[:, sorted_idx[: f + 1]]

        best_clf.fit(X1_f, y_train)
        YKNN = best_clf.predict(X2_f)
        scores[f] = np.round(accuracy_score(y_test, YKNN), 3)

    plt.figure()
    plt.plot(scores)
    plt.xlabel("Nombre de variables utilisées")
    plt.ylabel("Accuracy")
    plt.title("Évolution de l'accuracy en fonction du nombre de variables")
    plt.grid(True)
    plt.show()

    return scores

# ---------------------------------------------------------------------------
# Q6 : Paramétrage des classifieurs
# ---------------------------------------------------------------------------
def score_acc_prec(y_true, y_pred, positive=POSITIVE_CLASS):
    """
    Score = (accuracy + précision) / 2
    Utilisé comme métrique de GridSearchCV.
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=positive, zero_division=0)
    return 0.5 * (acc + prec)

from sklearn.model_selection import GridSearchCV

def tune_knn_with_gridsearch(X_train, y_train):
    """
    Tune les hyperparamètres du KNN avec GridSearchCV
    en optimisant (accuracy + précision) / 2.
    """
    # Grille d'hyperparamètres pour KNN
    param_grid = {
        "n_neighbors": np.arange(1, 15), # de 1 à 14 voisins 
        "weights": ["uniform", "distance"], # pondération uniforme ou distance, c'est les 2 options que nous avons trouvées sur la doc #https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html
        "metric": ["euclidean", "manhattan"], # différentes métriques de distance #https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.distance_metrics.html#sklearn.metrics.pairwise.distance_metrics
    }

    # Scoring custom : (accuracy + précision) / 2
    scorer = make_scorer(score_acc_prec,greater_is_better=True)

    knn = KNeighborsClassifier()

    grid = GridSearchCV(
        estimator=knn,
        param_grid=param_grid,
        scoring=scorer,
        cv=5, # divise les données en 5 parties, entraîne sur 4 et teste sur 1, répète 5 fois
    )

    grid.fit(X_train, y_train)

    print("Meilleurs hyperparamètres trouvés :")
    print(grid.best_params_)
    print(f"Meilleur score (moyenne CV) (acc+prec)/2 : {grid.best_score_:.4f}")

    return grid.best_estimator_


# def tune_mlp_with_gridsearch(X_train, y_train, positive=POSITIVE_CLASS):
#     """
#     Tune les hyperparamètres du MLP avec GridSearchCV
#     en optimisant (accuracy + précision) / 2.
# 
#     X_train : données d'entraînement
#     y_train : labels d'entraînement
#     positive : classe positive pour la précision
#     """
# 
# #    mlp = MLPClassifier(max_iter=500, random_state=1)
# 
#     # Grille d'hyperparamètres
#     param_grid = {
#         "hidden_layer_sizes": [(50,), (100,), (50, 50)],
#         "alpha": [0.0001, 0.001, 0.01],          # régularisation L2
#     }
# 
#     # Scoring
#     scorer = make_scorer(
#         lambda y_true, y_pred: score_acc_prec(y_true, y_pred, positive=positive),
#         greater_is_better=True
#     )
# 
#     grid = GridSearchCV(
#         estimator=best_model,
#         param_grid=param_grid,
#         scoring=scorer,
#         cv=5,
#     )
# 
#     grid.fit(X_train, y_train)
# 
#     print("Meilleurs hyperparamètres trouvés :")
#     print(grid.best_params_)
#     print(f"Meilleur score (moyenne CV) (acc+prec)/2 : {grid.best_score_:.4f}")
# 
#     # On renvoie directement le meilleur modèle entraîné
#     return grid.best_estimator_

# ---------------------------------------------------------------------------
# Q7 : Création d'une pipeline
# ---------------------------------------------------------------------------
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
import pickle

# class ScalePCAConcat(BaseEstimator, TransformerMixin):
#     """
#     Étape de prétraitement :
#     - StandardScaler sur X
#     - PCA sur X normalisé
#     - retourne [X_scaled | X_pca]
#     => correspond à ce que fait add_pca_components
#     """
#     def __init__(self, n_components=3):
#         self.n_components = n_components
#         self.scaler = None
#         self.pca = None

#     def fit(self, X, y=None):
#         self.scaler = StandardScaler().fit(X)
#         X_scaled = self.scaler.transform(X)
#         self.pca = PCA(n_components=self.n_components).fit(X_scaled)
#         return self

#     def transform(self, X):
#         X_scaled = self.scaler.transform(X)
#         X_pca = self.pca.transform(X_scaled)
#         return np.hstack([X_scaled, X_pca])


class ColumnSelector(BaseEstimator, TransformerMixin):
    """
    Sélectionne un sous-ensemble de colonnes de X
    (ici les n_features_opt meilleures variables selon sorted_idx).
    """
    def __init__(self, indices):
        self.indices = np.array(indices)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[:, self.indices]


# def create_credit_pipeline(sorted_idx,
#                            n_features_opt=10,
#                            hidden_layer_sizes=(100,),
#                            alpha=0.001,
#                            learning_rate_init=0.001):
#     """
#     Crée le pipeline d'apprentissage pour le crédit scoring :

#     - Normalisation + ACP + concaténation (3 premières composantes)
#     - Sélection des n_features_opt meilleures variables
#     - MLP avec les meilleurs hyperparamètres trouvés à la Q6

#     sorted_idx : indices des variables triées par importance (RandomForest, Q5)
#     n_features_opt : nombre optimal de variables (10)
#     hidden_layer_sizes, alpha, learning_rate_init :
#         hyperparamètres optimisés du MLP (Q6)
#     """

#     # On garde les n_features_opt premières variables
#     selected = sorted_idx[:n_features_opt]

#     clf = MLPClassifier(
#         hidden_layer_sizes=hidden_layer_sizes,
#         alpha=alpha,
#         learning_rate_init=learning_rate_init,
#         max_iter=500,
#         random_state=1,
#     )

#     pipe = Pipeline(steps=[
#         ("scale_pca", ScalePCAConcat(n_components=3)),
#         ("select_vars", ColumnSelector(indices=selected)),
#         ("clf", clf),
#     ])

#     return pipe


# def create_credit_pipeline_knn(sorted_idx,
#                                n_features_opt=10,
#                                n_neighbors=5,
#                                weights="uniform",
#                                metric="euclidean"):
#     """
#     Crée le pipeline d'apprentissage pour le crédit scoring avec KNN :

#     - Normalisation (StandardScaler)
#     - Sélection des n_features_opt meilleures variables
#     - KNN avec les meilleurs hyperparamètres trouvés à la Q6

#     sorted_idx : indices des variables triées par importance (RandomForest, Q5)
#     n_features_opt : nombre optimal de variables
#     n_neighbors, weights, metric : hyperparamètres optimisés du KNN (Q6)
    
#     Note: Pas d'ACP car KNN fonctionne mieux avec données normalisées seulement
#     """

#     # On garde les n_features_opt premières variables
#     selected = sorted_idx[:n_features_opt]

#     clf = KNeighborsClassifier(
#         n_neighbors=n_neighbors,
#         weights=weights,
#         metric=metric,
#     )

#     pipe = Pipeline(steps=[
#         ("scaler", StandardScaler()),
#         ("select_vars", ColumnSelector(indices=selected)),
#         ("clf", clf),
#     ])

#     return pipe


# def train_and_save_pipeline(X_train,
#                             y_train,
#                             sorted_idx,
#                             n_features_opt=10,
#                             hidden_layer_sizes=(100,),
#                             alpha=0.001,
#                             learning_rate_init=0.001,
#                             pickle_path="credit_scoring_pipeline.pkl"):
#     """
#     crée le pipeline, l'entraîne sur X_train / y_train
#     puis le sauvegarde dans un fichier pickle.

#     - X_train, y_train : données BRUTES d'entraînement
#     - sorted_idx : indices des variables triées par importance (RandomForest Q5)
#     - n_features_opt : nombre optimal de variables (10)
#     - hyperparamètres MLP : issus de la Q6
#     - pickle_path : chemin du fichier .pkl à créer

#     Retourne le pipeline entraîné.
#     """
#     pipe = create_credit_pipeline(
#         sorted_idx=sorted_idx,
#         n_features_opt=n_features_opt,
#         hidden_layer_sizes=hidden_layer_sizes,
#         alpha=alpha,
#         learning_rate_init=learning_rate_init,
#     )

#     pipe.fit(X_train, y_train)

#     with open(pickle_path, "wb") as f:
#         pickle.dump(pipe, f)

#     print(f"Pipeline entraîné et sauvegardé dans : {pickle_path}")
#     return pipe


# def train_and_save_pipeline_knn(X_train,
#                                 y_train,
#                                 sorted_idx,
#                                 n_features_opt=10,
#                                 n_neighbors=5,
#                                 weights="uniform",
#                                 metric="euclidean",
#                                 pickle_path="credit_scoring_pipeline.pkl"):
#     """
#     Crée le pipeline KNN, l'entraîne sur X_train / y_train
#     puis le sauvegarde dans un fichier pickle.

#     - X_train, y_train : données BRUTES d'entraînement
#     - sorted_idx : indices des variables triées par importance (RandomForest Q5)
#     - n_features_opt : nombre optimal de variables
#     - n_neighbors, weights, metric : hyperparamètres optimisés du KNN (Q6)
#     - pickle_path : chemin du fichier .pkl à créer

#     Retourne le pipeline entraîné.
#     """
#     pipe = create_credit_pipeline_knn(
#         sorted_idx=sorted_idx,
#         n_features_opt=n_features_opt,
#         n_neighbors=n_neighbors,
#         weights=weights,
#         metric=metric,
#     )

#     pipe.fit(X_train, y_train)

#     with open(pickle_path, "wb") as f:
#         pickle.dump(pipe, f)

#     print(f"Pipeline KNN entraîné et sauvegardé dans : {pickle_path}")
#     return pipe

def train_and_save_pipeline_knn(X_train,
                                y_train,
                                sorted_idx,
                                n_features_opt=8,
                                n_neighbors=10,
                                weights="uniform",
                                metric="manhattan",
                                pickle_path="credit_scoring_pipeline.pkl"):
    """
    Crée le pipeline KNN, l'entraîne sur X_train / y_train
    puis le sauvegarde dans un fichier pickle.

    - X_train, y_train : données BRUTES d'entraînement
    - sorted_idx : indices des variables triées par importance (RandomForest Q5)
    - n_features_opt : nombre optimal de variables
    - n_neighbors, weights, metric : hyperparamètres optimisés du KNN (Q6)
    - pickle_path : chemin du fichier .pkl à créer

    Retourne le pipeline entraîné.
    """
    # On garde les n_features_opt premières variables
    selected = sorted_idx[:n_features_opt]

    clf = KNeighborsClassifier(
        n_neighbors=n_neighbors,
        weights=weights,
        metric=metric,
    )

    pipe = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("select_vars", ColumnSelector(indices=selected)),
        ("clf", clf),
    ])

    pipe.fit(X_train, y_train)

    with open(pickle_path, "wb") as f:
        pickle.dump(pipe, f)

    print(f"Pipeline KNN entraîné et sauvegardé dans : {pickle_path}")
    return pipe
# ---------------------------------------------------------------------------
# Q8 : Orchestration
# ---------------------------------------------------------------------------
from sklearn.model_selection import train_test_split

def pipeline_generation_train_test_split(df, pickle_path="pipeline.pkl"):
    """
    Fonction d'orchestration qui exécute toutes les étapes Q2-Q7 :
    - Test sur données brutes, normalisées, et avec ACP
    - Sélection des meilleures variables
    - Tuning des hyperparamètres
    - Création et sauvegarde du pipeline
    """

    # Q1 : Préparation des données
    X = df.drop("Status", axis=1).values
    y = df["Status"].values
    feature_names = list(df.drop("Status", axis=1).columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.5, random_state=1, stratify=y
    )

    # Q2 : Test sur données brutes
    print("=== Q2 : Données brutes ===")
    run_classifiers_train_test(models, X_train, X_test, y_train, y_test)

    # Q3 : Test sur données normalisées
    print("\n=== Q3 : Données normalisées ===")
    X_train_scaled, X_test_scaled = prepare_data_with_scaling(X_train, X_test)
    run_classifiers_train_test(models, X_train_scaled, X_test_scaled, y_train, y_test)

    # Q4 : Test sur données normalisées + ACP
    print("\n=== Q4 : Données normalisées + ACP ===")
    X_train_pca, X_test_pca = add_pca_components(X_train_scaled, X_test_scaled)
    run_classifiers_train_test(models, X_train_pca, X_test_pca, y_train, y_test)

    # Choix retenu : données normalisées sans ACP
    X_train_fs, X_test_fs = X_train_scaled, X_test_scaled

    # Q5 : Sélection de variables
    print("\n=== Q5 : Sélection de variables ===")
    sorted_idx, _, _ = feature_importance_rf(X_train_fs, y_train, feature_names)
    scores = feature_selection_curve(best_model, X_train_fs, X_test_fs, y_train, y_test, sorted_idx)
    n_features_opt = int(np.argmax(scores)) + 1
    print(f"Nombre optimal de variables : {n_features_opt}")

    # Q6 : Tuning KNN
    print("\n=== Q6 : Tuning KNN ===")
    X_train_sel = X_train_fs[:, sorted_idx[:n_features_opt]]
    best_knn = tune_knn_with_gridsearch(X_train_sel, y_train)

    # Q7 : Pipeline final
    print("\n=== Q7 : Création du pipeline ===")
    pipe = train_and_save_pipeline_knn(
        X_train=X_train,
        y_train=y_train,
        sorted_idx=sorted_idx,
        n_features_opt=n_features_opt,
        n_neighbors=best_knn.n_neighbors,
        weights=best_knn.weights,
        metric=best_knn.metric,
        pickle_path=pickle_path
    )

    print("\n=== Pipeline généré et sauvegardé ===")
    return pipe

# ---------------------------------------------------------------------------
# Q9 : API avec FastAPI
# ---------------------------------------------------------------------------
from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

# Charger le pipeline
with open("pipeline.pkl", "rb") as f:
    pipe = pickle.load(f)

# Créer l'application FastAPI
app = FastAPI(title="API Credit Scoring")

# Définir le format des données en entrée (les 13 features)
class Client(BaseModel):
    Seniority: float
    Home: float
    Time: float
    Age: float
    Marital: float
    Records: float
    Job: float
    Expenses: float
    Income: float
    Assets: float
    Debt: float
    Amount: float
    Price: float

@app.get("/")
def root():
    return {"message": "API Credit Scoring - utilisez /predict/ pour faire une prédiction"}

@app.post("/predict/")
def predict(client: Client):
    # Convertir en array numpy (ordre des colonnes du dataset original)
    X = np.array([[
        client.Seniority,
        client.Home,
        client.Time,
        client.Age,
        client.Marital,
        client.Records,
        client.Job,
        client.Expenses,
        client.Income,
        client.Assets,
        client.Debt,
        client.Amount,
        client.Price
    ]])
    
    # Prédiction
    prediction = pipe.predict(X)[0]
    
    # Probabilités (KNN supporte predict_proba)
    probas = pipe.predict_proba(X)[0]
    
    return {
        "prediction": int(prediction),
        "probabilite_classe_0": round(float(probas[0]), 4),
        "probabilite_classe_1": round(float(probas[1]), 4)
    }