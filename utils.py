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
from sklearn.decomposition import PCA

# Classe positive (1 = client fiable)
POSITIVE_CLASS = 1

# ---------------------------------------------------------------------------
# Dictionnaire des modèles utilisés
# ---------------------------------------------------------------------------
models = {
    "CART": DecisionTreeClassifier(random_state=1),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "MLP": MLPClassifier(hidden_layer_sizes=(40, 20), max_iter=500, random_state=1),
}

best_model = models["MLP"]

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
    Ici, le critère métier choisi est la précision de la classe positive.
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
    meilleur_critere = prec   # mettre prec / rec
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
    print(f"AUC : {roc_auc:.4f}")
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

def tune_mlp_with_gridsearch(X_train, y_train):
    """
    Tune les hyperparamètres du MLP avec GridSearchCV
    en optimisant (accuracy + précision) / 2.
    """
    param_grid = {
                "hidden_layer_sizes": [(20, 10), (30, 15), (40, 20), (50, 25), (60, 30)],   
            }

    scorer = make_scorer(score_acc_prec, greater_is_better=True)

    mlp = MLPClassifier(max_iter=500, random_state=1)

    grid = GridSearchCV(
        estimator=mlp,
        param_grid=param_grid,
        scoring=scorer,
        cv=5,
    )

    grid.fit(X_train, y_train)

    print("Meilleurs hyperparamètres trouvés :")
    print(grid.best_params_)
    print(f"Meilleur score (moyenne CV) (acc+prec)/2 : {grid.best_score_:.4f}")

    return grid.best_estimator_
# ---------------------------------------------------------------------------
# Q7 : Création d'une pipeline
# ---------------------------------------------------------------------------
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
import pickle

def train_and_save_pipeline_q7(
    X_train,
    y_train,
    n_features_opt,
    hidden_layer_sizes,
    pickle_path="pipeline.pkl",
    pca_statement=False
):
    """
    Q7 : Pipeline adaptatif avec ou sans PCA.

    Étapes selon pca_statement :
      - Si pca_statement=False (par défaut) :
        1) StandardScaler : normalisation des données
        2) RFE + RandomForest : sélection des n_features_opt meilleures variables
        3) MLP : classifieur final optimisé
      
      - Si pca_statement=True :
        1) StandardScaler : normalisation des données
        2) RFE + RandomForest : sélection des n_features_opt meilleures variables
        3) PCA : réduction à 3 composantes principales
        4) MLP : classifieur final optimisé
    """

    if pca_statement:
        # Pipeline AVEC ACP
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("rfe", RFE(
                estimator=RandomForestClassifier(
                    n_estimators=1000,
                    random_state=1
                ),
                n_features_to_select=n_features_opt
            )),
            ("pca", PCA(n_components=3)),
            ("mlp", MLPClassifier(
                random_state=1,
                activation="relu",
                hidden_layer_sizes=hidden_layer_sizes,
                max_iter=500
            )),
        ])
        print(f"Pipeline créé : StandardScaler → RFE({n_features_opt} vars) → PCA(3) → MLP{hidden_layer_sizes}")
    else:
        # Pipeline SANS ACP
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("rfe", RFE(
                estimator=RandomForestClassifier(
                    n_estimators=1000,
                    random_state=1
                ),
                n_features_to_select=n_features_opt
            )),
            ("mlp", MLPClassifier(
                random_state=1,
                activation="relu",
                hidden_layer_sizes=hidden_layer_sizes,
                max_iter=500
            )),
        ])
        print(f"Pipeline créé : StandardScaler → RFE({n_features_opt} vars) → MLP{hidden_layer_sizes}")

    # Entraînement du pipeline
    pipeline.fit(X_train, y_train)

    # Sauvegarde dans un pickle
    with open(pickle_path, "wb") as f:
        pickle.dump(pipeline, f)

    print(f"Pipeline entraîné et sauvegardé dans : {pickle_path}")
    return pipeline

# ---------------------------------------------------------------------------
# Q8 : Orchestration
# ---------------------------------------------------------------------------
from sklearn.model_selection import train_test_split

def pipeline_generation_train_test_split(df, pickle_path="pipeline.pkl"):
    """
    Fonction d'orchestration qui exécute toutes les étapes Q2-Q7 :
    - Test sur données brutes, normalisées, et avec ACP
    - Comparaison automatique et choix de la meilleure stratégie
    - Sélection des meilleures variables
    - Tuning des hyperparamètres
    - Création et sauvegarde du pipeline (avec ou sans ACP selon le meilleur score)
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
    best_model_raw = run_classifiers_train_test(models, X_train, X_test, y_train, y_test)
    
    # Calculer le score pour données brutes
    best_model_raw.fit(X_train, y_train)
    y_pred_raw = best_model_raw.predict(X_test)
    score_raw = score_acc_prec(y_test, y_pred_raw)

    # Q3 : Test sur données normalisées
    print("\n=== Q3 : Données normalisées ===")
    X_train_scaled, X_test_scaled = prepare_data_with_scaling(X_train, X_test)
    best_model_norm = run_classifiers_train_test(models, X_train_scaled, X_test_scaled, y_train, y_test)
    
    # Calculer le score pour données normalisées
    best_model_norm.fit(X_train_scaled, y_train)
    y_pred_norm = best_model_norm.predict(X_test_scaled)
    score_norm = score_acc_prec(y_test, y_pred_norm)

    # Q4 : Test sur données normalisées + ACP
    print("\n=== Q4 : Données normalisées + ACP ===")
    X_train_pca, X_test_pca = add_pca_components(X_train_scaled, X_test_scaled)
    best_model_pca = run_classifiers_train_test(models, X_train_pca, X_test_pca, y_train, y_test)
    
    # Calculer le score pour données normalisées + ACP
    best_model_pca.fit(X_train_pca, y_train)
    y_pred_pca = best_model_pca.predict(X_test_pca)
    score_pca = score_acc_prec(y_test, y_pred_pca)

    # Comparaison et choix de la meilleure stratégie
    print("\n" + "="*80)
    print("COMPARAISON DES STRATÉGIES")
    print("="*80)
    print(f"Score données brutes          : {score_raw:.4f}")
    print(f"Score données normalisées     : {score_norm:.4f}")
    print(f"Score données normalisées+ACP : {score_pca:.4f}")
    
    if score_pca > score_norm and score_pca > score_raw:
        print("\n Stratégie retenue : Données normalisées AVEC ACP")
        X_train_fs, X_test_fs = X_train_pca, X_test_pca
        feature_names_extended = feature_names + ['PC1', 'PC2', 'PC3']
        use_pca = True
    elif score_norm >= score_raw:
        print("\n Stratégie retenue : Données normalisées SANS ACP")
        X_train_fs, X_test_fs = X_train_scaled, X_test_scaled
        feature_names_extended = feature_names
        use_pca = False
    else:
        print("\n Stratégie retenue : Données brutes (pas de normalisation)")
        X_train_fs, X_test_fs = X_train, X_test
        feature_names_extended = feature_names
        use_pca = False
    print("="*80)

    # Q5 : Sélection de variables
    print("\n=== Q5 : Sélection de variables ===")
    sorted_idx, _, _ = feature_importance_rf(X_train_fs, y_train, feature_names_extended)
    scores = feature_selection_curve(best_model, X_train_fs, X_test_fs, y_train, y_test, sorted_idx)
    n_features_opt = int(np.argmax(scores)) + 1
    print(f"Nombre optimal de variables : {n_features_opt}")

    # Q6 : Tuning MLP
    print("\n=== Q6 : Tuning MLP ===")
    X_train_sel = X_train_fs[:, sorted_idx[:n_features_opt]]
    best_mlp = tune_mlp_with_gridsearch(X_train_sel, y_train)

    # Q7 : Pipeline final (avec ou sans ACP selon la stratégie choisie)
    print("\n=== Q7 : Création du pipeline ===")
    pipe = train_and_save_pipeline_q7(
        X_train=X_train,
        y_train=y_train,
        n_features_opt=n_features_opt,
        hidden_layer_sizes=best_mlp.hidden_layer_sizes,
        pickle_path=pickle_path,
        pca_statement=use_pca
    )

    print("\n=== Pipeline MLP généré et sauvegardé ===")
    return pipe

# ---------------------------------------------------------------------------
# Q10 : Comparaison d'algorithmes avec validation croisée
# ---------------------------------------------------------------------------
from sklearn.ensemble import (
    RandomForestClassifier,
    BaggingClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier
)
from sklearn.model_selection import KFold, cross_val_score
from sklearn.base import clone
import time

def get_classifiers_q10():
    """
    Retourne un nouveau dictionnaire de classifieurs pour Q10.
    Créer de nouvelles instances à chaque appel évite les effets de bord.
    """
    classifiers = {
        'CART': DecisionTreeClassifier(random_state=1),
        'ID3': DecisionTreeClassifier(criterion='entropy', random_state=1),
        'DecisionStump': DecisionTreeClassifier(max_depth=1, random_state=1),
        'AdaBoost': AdaBoostClassifier(n_estimators=200, random_state=1, algorithm='SAMME'),

    }
    return classifiers

def run_classifiers_cv(clfs, X, y, cv_splits=10, positive=POSITIVE_CLASS, scoring_function=None, selection_criterion='custom_score'):
    """
    Compare plusieurs classifieurs avec validation croisée (10-fold par défaut).
    
    Pour chaque classifieur, calcule et affiche :
    - Accuracy (moyenne ± écart-type)
    - AUC (moyenne ± écart-type)
    - Score personnalisé (moyenne ± écart-type)
    - Temps d'exécution
    
    Paramètres :
    - clfs : dictionnaire {nom: classifieur}
    - X, y : données et cibles
    - cv_splits : nombre de folds (défaut=10)
    - positive : classe positive pour le calcul de la précision
    - scoring_function : fonction de scoring personnalisée (défaut=score_acc_prec)
                        Doit accepter (y_true, y_pred) et retourner un score
    - selection_criterion : critère pour sélectionner le meilleur ('auc', 'accuracy', 'custom_score')
                          défaut='custom_score'
    
    Retourne : (best_clf_name, best_clf, results)
    """
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=0)
    
    # Utiliser la fonction de scoring fournie ou celle par défaut
    if scoring_function is None:
        scoring_function = score_acc_prec
    
    # Scorer personnalisé
    scorer_custom = make_scorer(scoring_function, positive=positive)
    
    results = {}
    
    # Créer une liste des items AVANT la boucle pour éviter les problèmes d'itération
    classifiers_list = list(clfs.items())
    
    print(f"\n{'='*80}")
    print(f"Comparaison de {len(classifiers_list)} classifieurs avec {cv_splits}-fold cross-validation")
    print(f"{'='*80}\n")
    
    for name, clf in classifiers_list:
        print(f"--- {name} ---")
        
        # Cloner le classifieur pour éviter les effets de bord
        clf_copy = clone(clf)
        
        start_time = time.time()
        
        # Accuracy
        cv_acc = cross_val_score(clf_copy, X, y, cv=kf, scoring='accuracy')
        
        # AUC
        cv_auc = cross_val_score(clf_copy, X, y, cv=kf, scoring='roc_auc')
        
        # Score personnalisé (accuracy + précision)/2
        cv_custom = cross_val_score(clf_copy, X, y, cv=kf, scoring=scorer_custom)
        
        elapsed_time = time.time() - start_time
        
        # Stockage des résultats
        results[name] = {
            'accuracy': (np.mean(cv_acc), np.std(cv_acc)),
            'auc': (np.mean(cv_auc), np.std(cv_auc)),
            'custom_score': (np.mean(cv_custom), np.std(cv_custom)),
            'time': elapsed_time
        }
        
        # Affichage
        print(f"  Accuracy:           {np.mean(cv_acc):.4f} ± {np.std(cv_acc):.4f}")
        print(f"  AUC:                {np.mean(cv_auc):.4f} ± {np.std(cv_auc):.4f}")
        print(f"  (Acc+Prec)/2:       {np.mean(cv_custom):.4f} ± {np.std(cv_custom):.4f}")
        print(f"  Temps d'exécution:  {elapsed_time:.2f}s\n")
    
    # Identifier le meilleur selon le critère choisi
    if selection_criterion not in ['auc', 'accuracy', 'custom_score']:
        selection_criterion = 'custom_score'
    
    best_name = max(results, key=lambda k: results[k][selection_criterion][0])
    best_score = results[best_name][selection_criterion][0]
    
    # Créer une nouvelle instance du meilleur classifieur et l'entraîner
    best_clf = clone(clfs[best_name])
    best_clf.fit(X, y)
    
    print(f"{'='*80}")
    print(f" Meilleur classifieur : {best_name}")
    
    if selection_criterion == 'auc':
        print(f"   AUC : {best_score:.4f}")
    elif selection_criterion == 'accuracy':
        print(f"   Accuracy : {best_score:.4f}")
    else:
        print(f"   Score (Acc+Prec)/2 : {best_score:.4f}")
    
    print(f"{'='*80}\n")
    
    return best_name, best_clf, results

def tune_best_classifier_cv(clf_name, X_train, y_train, scoring_function=None):
    """
    Optimise les hyperparamètres du meilleur classifieur identifié en Q10.
    Adapte les grilles de recherche selon le type de classifieur.
    
    Paramètres :
    - clf_name : nom du classifieur à tuner
    - X_train, y_train : données d'entraînement
    - scoring_function : fonction de scoring personnalisée (défaut=score_acc_prec)
    
    Retourne le meilleur estimateur.
    """
    # Utiliser la fonction de scoring fournie ou celle par défaut
    if scoring_function is None:
        scoring_function = score_acc_prec
    
    scorer = make_scorer(scoring_function, greater_is_better=True)
    
    # Grilles de paramètres selon le classifieur
    param_grids = {
        'CART': {
            'max_depth': [3, 5, 10, 15, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        },
        'ID3': {
            'max_depth': [3, 5, 10, 15, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        },
        'MLP': {
            'hidden_layer_sizes': [(20, 10), (30, 15), (40, 20), (50, 25), (60, 30)]
        },
        'KNN': {
            'n_neighbors': [3, 5, 7, 10, 15],
            'weights': ['uniform', 'distance']
        },
        'RandomForest': {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5]
        },
        'Bagging': {
            'n_estimators': [100, 200, 300],
            'max_samples': [0.5, 0.7, 1.0]
        },
        'AdaBoost': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.5, 1.0, 1.5]
        },
        'XGBoost': {
            'n_estimators': [100, 200, 300],
            'learning_rate': [0.01, 0.1, 0.3],
            'max_depth': [3, 5, 7]
        }
    }
    
    # Récupérer la grille ou utiliser une grille par défaut
    param_grid = param_grids.get(clf_name, {})
    
    # Créer le classifieur de base
    if clf_name == 'CART':
        base_clf = DecisionTreeClassifier(random_state=1)
    elif clf_name == 'ID3':
        base_clf = DecisionTreeClassifier(criterion='entropy', random_state=1)
    elif clf_name == 'MLP':
        base_clf = MLPClassifier(max_iter=500, random_state=1)
    elif clf_name == 'KNN':
        base_clf = KNeighborsClassifier()
    elif clf_name == 'RandomForest':
        base_clf = RandomForestClassifier(random_state=1)
    elif clf_name == 'Bagging':
        base_clf = BaggingClassifier(random_state=1)
    elif clf_name == 'AdaBoost':
        base_clf = AdaBoostClassifier(random_state=1, algorithm='SAMME')
    elif clf_name == 'XGBoost':
        base_clf = GradientBoostingClassifier(random_state=1)
    else:
        base_clf = DecisionTreeClassifier(random_state=1)
    
    if not param_grid:
        print(f"Pas de grille de paramètres définie pour {clf_name}, retour du classifieur par défaut.")
        base_clf.fit(X_train, y_train)
        return base_clf
    
    grid = GridSearchCV(
        estimator=base_clf,
        param_grid=param_grid,
        scoring=scorer,
        cv=5,
        n_jobs=-1
    )
    
    grid.fit(X_train, y_train)
    
    print(f"\n=== Tuning {clf_name} ===")
    print(f"Meilleurs hyperparamètres : {grid.best_params_}")
    print(f"Meilleur score (Acc+Prec)/2 : {grid.best_score_:.4f}")
    
    return grid.best_estimator_

def train_and_save_pipeline_generic(X_train, y_train, n_features_opt, best_clf, 
                                   use_pca=False,
                                   pickle_path="pipeline_cv.pkl"):
    """
    Crée et sauvegarde un pipeline générique avec le meilleur classifieur.
    Utilise RFE pour la sélection de variables (comme dans Q7).
    """
    
    if use_pca:
        # Pipeline AVEC ACP
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("rfe", RFE(
                estimator=RandomForestClassifier(
                    n_estimators=1000,
                    random_state=1
                ),
                n_features_to_select=n_features_opt
            )),
            ("pca", PCA(n_components=3)),
            ("clf", best_clf),
        ])
        print(f"Pipeline créé : StandardScaler → RFE({n_features_opt} vars) → PCA(3) → {type(best_clf).__name__}")
    else:
        # Pipeline SANS ACP
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("rfe", RFE(
                estimator=RandomForestClassifier(
                    n_estimators=1000,
                    random_state=1
                ),
                n_features_to_select=n_features_opt
            )),
            ("clf", best_clf),
        ])
        print(f"Pipeline créé : StandardScaler → RFE({n_features_opt} vars) → {type(best_clf).__name__}")

    # Entraînement du pipeline
    pipeline.fit(X_train, y_train)

    # Sauvegarde dans un pickle
    with open(pickle_path, "wb") as f:
        pickle.dump(pipeline, f)

    print(f"Pipeline entraîné et sauvegardé dans : {pickle_path}")
    return pipeline

def pipeline_generation_cv(df, target_column="Status", pickle_path="pipeline_cv.pkl", scoring_function=None, selection_criterion='custom_score'):
    """
    Orchestration complète de la Question 10 :
    1. Comparaison des classifieurs avec validation croisée sur :
       - Données brutes
       - Données normalisées
       - Données normalisées + ACP
    2. Identification du meilleur algorithme
    3. Sélection de variables avec le meilleur algorithme
    4. Tuning des hyperparamètres
    5. Création et sauvegarde du pipeline final
    
    Paramètres :
    - df : DataFrame avec les données
    - target_column : nom de la colonne cible à prédire (défaut="Status")
    - pickle_path : chemin pour sauvegarder le pipeline
    - scoring_function : fonction de scoring personnalisée (défaut=score_acc_prec)
    - selection_criterion : critère de sélection du meilleur ('auc', 'accuracy', 'custom_score')
    
    Retourne le pipeline final.
    """
    print("\n" + "="*80)
    print("Q10 : PIPELINE AVEC VALIDATION CROISÉE")
    print(f"Colonne cible : {target_column}")
    print(f"Critère de sélection : {selection_criterion.upper()}")
    if scoring_function is not None:
        print(f"Scorer personnalisé : {scoring_function.__name__}")
    print("="*80)
    
    # Préparation des données
    X = df.drop(target_column, axis=1).values
    y = df[target_column].values
    feature_names = list(df.drop(target_column, axis=1).columns)
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.5, random_state=1, stratify=y
    )
    
    # Q10.2 : Comparaison sur données brutes
    print("\n### Q10.2 : Données brutes ###")
    _, _, results_raw = run_classifiers_cv(
        get_classifiers_q10(), X_train, y_train, scoring_function=scoring_function, selection_criterion=selection_criterion
    )
    
    # Q10.3 : Comparaison sur données normalisées
    print("\n### Q10.3 : Données normalisées ###")
    X_train_scaled, X_test_scaled = prepare_data_with_scaling(X_train, X_test)
    best_name_norm, best_clf_norm, results_norm = run_classifiers_cv(
        get_classifiers_q10(), X_train_scaled, y_train, scoring_function=scoring_function, selection_criterion=selection_criterion
    )
    
    # Q10.4 : Comparaison sur données normalisées + ACP
    print("\n### Q10.4 : Données normalisées + ACP ###")
    X_train_pca, X_test_pca = add_pca_components(X_train_scaled, X_test_scaled)
    best_name_pca, best_clf_pca, results_pca = run_classifiers_cv(
        get_classifiers_q10(), X_train_pca, y_train, scoring_function=scoring_function, selection_criterion=selection_criterion
    )
    
    # Choix : comparer les meilleurs scores pour choisir la stratégie
    best_score_norm = results_norm[best_name_norm]['custom_score'][0]
    best_score_pca = results_pca[best_name_pca]['custom_score'][0]
    
    # Sélection de la stratégie selon le meilleur score
    if best_score_pca > best_score_norm:
        print("\n Stratégie retenue : Données normalisées avec ACP")
        print(f" Meilleur algorithme : {best_name_pca}")
        print(f" Score (Acc+Prec)/2 : {best_score_pca:.4f}\n")
        X_train_cv_eval, X_test_cv_eval = X_train_pca, X_test_pca
        best_name_final = best_name_pca
        best_clf_final = best_clf_pca
        use_pca = True
    else:
        print("\n Stratégie retenue : Données normalisées (sans ACP)")
        print(f" Meilleur algorithme : {best_name_norm}")
        print(f" Score (Acc+Prec)/2 : {best_score_norm:.4f}\n")
        X_train_cv_eval, X_test_cv_eval = X_train_scaled, X_test_scaled
        best_name_final = best_name_norm
        best_clf_final = best_clf_norm
        use_pca = False
    
    # Q10.5 : Sélection de variables avec le meilleur algorithme
    print("\n### Q10.5 : Sélection de variables ###")
    print("Note : Le pipeline utilise RFE qui sélectionne parmi les 13 variables originales,")
    print("       pas parmi les composantes PCA. On fait donc la sélection sur données normalisées.")
    
    # Toujours utiliser les données normalisées (13 features) pour la sélection
    # car le RFE dans le pipeline travaille sur les variables originales
    sorted_idx, _, _ = feature_importance_rf(X_train_scaled, y_train, feature_names)
    
    # Courbe d'évolution de l'accuracy en fonction du nombre de variables
    # Utiliser X_train_cv_eval pour tester (avec ou sans PCA selon la stratégie)
    scores = feature_selection_curve(
        best_clf_final,
        X_train_cv_eval,
        X_test_cv_eval,
        y_train,
        y_test,
        sorted_idx
    )
    best_n_features = int(np.argmax(scores)) + 1
    print(f"Nombre optimal de variables : {best_n_features}")
    print(f"Score avec {best_n_features} variables : {scores[best_n_features-1]:.4f}")
    
    # Q10.6 : Tuning des hyperparamètres
    print("\n### Q10.6 : Tuning {best_name_final} ###")
    X_train_opt = X_train_cv_eval[:, sorted_idx[:best_n_features]]
    best_clf_tuned = tune_best_classifier_cv(
        best_name_final, X_train_opt, y_train, scoring_function=scoring_function
    )
    
    # Q10.7 : Création du pipeline final
    print("\n### Q10.7 : Création du pipeline final ###")
    pipe = train_and_save_pipeline_generic(
        X_train=X_train,
        y_train=y_train,
        n_features_opt=best_n_features,
        best_clf=best_clf_tuned,
        use_pca=use_pca,
        pickle_path=pickle_path
    )
    
    return pipe


def compare_algorithms_raw_vs_normalized(X, y, test_size=0.5, random_state=1, 
                                         selection_criterion='auc', cv_splits=10):

    from sklearn.model_selection import train_test_split
    
    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Train : {X_train.shape}, Test : {X_test.shape}\n")
    print("="*80)
    print(f"COMPARAISON DES ALGORITHMES (Critère: {selection_criterion.upper()})")
    print("="*80)
    
    # Raw data comparison
    print("\n### Données brutes ###")
    best_name_raw, best_clf_raw, results_raw = run_classifiers_cv(
        get_classifiers_q10(), X_train, y_train, 
        cv_splits=cv_splits, selection_criterion=selection_criterion
    )
    
    # Normalized data comparison
    print("\n" + "="*80)
    print("### Données normalisées (StandardScaler) ###")
    print("="*80)
    X_train_scaled, X_test_scaled = prepare_data_with_scaling(X_train, X_test)
    
    best_name_norm, best_clf_norm, results_norm = run_classifiers_cv(
        get_classifiers_q10(), X_train_scaled, y_train,
        cv_splits=cv_splits, selection_criterion=selection_criterion
    )
    
    # Summary comparison
    print(f"\n{'='*60}")
    print(f"Meilleur (brutes)     : {best_name_raw} (AUC={results_raw[best_name_raw]['auc'][0]:.4f})")
    print(f"Meilleur (normalisées): {best_name_norm} (AUC={results_norm[best_name_norm]['auc'][0]:.4f})")
    
    # Test evaluation
    y_pred_raw = best_clf_raw.predict(X_test)
    y_pred_norm = best_clf_norm.predict(X_test_scaled)
    
    acc_raw = accuracy_score(y_test, y_pred_raw)
    acc_norm = accuracy_score(y_test, y_pred_norm)
    
    print(f"\nTest accuracy (brutes)     : {acc_raw:.4f}")
    print(f"Test accuracy (normalisées): {acc_norm:.4f}")
    
    return {
        'X_train': X_train, 'X_test': X_test,
        'X_train_scaled': X_train_scaled, 'X_test_scaled': X_test_scaled,
        'y_train': y_train, 'y_test': y_test,
        'best_name_raw': best_name_raw, 'best_clf_raw': best_clf_raw, 'results_raw': results_raw,
        'best_name_norm': best_name_norm, 'best_clf_norm': best_clf_norm, 'results_norm': results_norm
    }