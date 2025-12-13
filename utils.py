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
            ("SS", StandardScaler()),
            ("FU", FeatureUnion([
                ('SS', StandardScaler())  ,
                ('PCA', PCA(n_components=3))
            ])),
            ("RFE", RFE(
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
        'MLP': MLPClassifier(hidden_layer_sizes=(20, 10), max_iter=500, random_state=1),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'RandomForest': RandomForestClassifier(n_estimators=200, random_state=1),
        'Bagging': BaggingClassifier(n_estimators=200, random_state=1),
        'AdaBoost': AdaBoostClassifier(n_estimators=200, random_state=1, algorithm='SAMME'),
        'XGBoost': GradientBoostingClassifier(n_estimators=200, random_state=1),
    }
    return classifiers

def run_classifiers_cv(clfs, X, y, cv_splits=10, positive=POSITIVE_CLASS, selection_criterion='custom_score'):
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
    - selection_criterion : critère pour sélectionner le meilleur ('auc', 'accuracy', 'custom_score')
                          défaut='custom_score'
    
    Retourne : (best_clf_name, best_clf, results)
    """
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=0)
    
    # Scorer personnalisé
    scorer_custom = make_scorer(score_acc_prec, positive=positive)
    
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

def tune_best_classifier_cv(clf_name, X_train, y_train):
    """
    Optimise les hyperparamètres du meilleur classifieur identifié en Q10.
    Adapte les grilles de recherche selon le type de classifieur.
    
    Paramètres :
    - clf_name : nom du classifieur à tuner
    - X_train, y_train : données d'entraînement
    
    Retourne le meilleur estimateur.
    """
    scorer = make_scorer(score_acc_prec, greater_is_better=True)
    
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

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier
import pickle

def train_and_save_pipeline_generic(X_train, y_train, n_features_opt, best_clf, 
                                   use_pca=False,
                                   pickle_path="pipeline_cv.pkl"):
    """
    Crée et sauvegarde un pipeline générique avec le meilleur classifieur.
    Utilise FeatureUnion pour concaténer les features avec PCA (comme correction prof).
    """
    
    if use_pca:
        # Pipeline AVEC ACP
        pipeline = Pipeline([
            ("SS", StandardScaler()),
            ("FU", FeatureUnion([
                ('SS', StandardScaler()),
                ('PCA', PCA(n_components=3))
            ])),
            ("RFE", RFE(
                estimator=RandomForestClassifier(
                    n_estimators=1000,
                    random_state=1
                ),
                n_features_to_select=n_features_opt  # 8 dans votre cas
            )),
            ("CLF", best_clf),
        ])
        print(f"Pipeline créé : StandardScaler → FeatureUnion[13 orig + PCA(3)] → RFE({n_features_opt}) → {type(best_clf).__name__}")
        
    else:
        # Pipeline SANS ACP
        pipeline = Pipeline([
            ("SS", StandardScaler()),
            ("RFE", RFE(
                estimator=RandomForestClassifier(
                    n_estimators=1000,
                    random_state=1
                ),
                n_features_to_select=n_features_opt
            )),
            ("CLF", best_clf),
        ])
        print(f"Pipeline créé : StandardScaler → RFE({n_features_opt}) → {type(best_clf).__name__}")

    # Entraînement du pipeline
    pipeline.fit(X_train, y_train)

    # Sauvegarde dans un pickle
    with open(pickle_path, "wb") as f:
        pickle.dump(pipeline, f)

    print(f"Pipeline entraîné et sauvegardé dans : {pickle_path}")
    return pipeline

def pipeline_generation_cv(df, target_column="Status", pickle_path="pipeline_cv.pkl", selection_criterion='custom_score'):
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
    - selection_criterion : critère de sélection du meilleur ('auc', 'accuracy', 'custom_score')
    
    Retourne le pipeline final.
    """
    print("\n" + "="*80)
    print("Q10 : PIPELINE AVEC VALIDATION CROISÉE")
    print(f"Colonne cible : {target_column}")
    print(f"Critère de sélection : {selection_criterion.upper()}")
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
        get_classifiers_q10(), X_train, y_train, selection_criterion=selection_criterion
    )
    
    # Q10.3 : Comparaison sur données normalisées
    print("\n### Q10.3 : Données normalisées ###")
    X_train_scaled, X_test_scaled = prepare_data_with_scaling(X_train, X_test)
    best_name_norm, best_clf_norm, results_norm = run_classifiers_cv(
        get_classifiers_q10(), X_train_scaled, y_train, selection_criterion=selection_criterion
    )
    
    # Q10.4 : Comparaison sur données normalisées + ACP
    print("\n### Q10.4 : Données normalisées + ACP ###")
    X_train_pca, X_test_pca = add_pca_components(X_train_scaled, X_test_scaled)
    best_name_pca, best_clf_pca, results_pca = run_classifiers_cv(
        get_classifiers_q10(), X_train_pca, y_train, selection_criterion=selection_criterion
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
        best_name_final, X_train_opt, y_train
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


# ---------------------------------------------------------------------------
# Partie II : Fonctions pour le traitement des données hétérogènes
# ---------------------------------------------------------------------------

def compare_label_vs_onehot(results_label_raw, results_label_norm, 
                             results_onehot_raw, results_onehot_norm,
                             best_name_label_raw, best_name_label_norm,
                             best_name_onehot_raw, best_name_onehot_norm,
                             X_train_label, X_train_onehot):
    """
    Compare les résultats obtenus avec Label Encoding vs One-Hot Encoding.
    
    Paramètres :
    - results_label_raw : dict des résultats avec Label Encoding (brutes)
    - results_label_norm : dict des résultats avec Label Encoding (normalisées)
    - results_onehot_raw : dict des résultats avec One-Hot Encoding (brutes)
    - results_onehot_norm : dict des résultats avec One-Hot Encoding (normalisées)
    - best_name_label_raw : nom du meilleur algorithme (Label, brutes)
    - best_name_label_norm : nom du meilleur algorithme (Label, normalisées)
    - best_name_onehot_raw : nom du meilleur algorithme (One-Hot, brutes)
    - best_name_onehot_norm : nom du meilleur algorithme (One-Hot, normalisées)
    - X_train_label : jeu d'entraînement avec Label Encoding
    - X_train_onehot : jeu d'entraînement avec One-Hot Encoding
    
    Affiche :
    - Synthèse comparative détaillée
    - Tableau de gains/pertes par algorithme
    """
    print("\n" + "="*80)
    print("SYNTHÈSE - LABEL ENCODING vs ONE-HOT ENCODING")
    print("="*80)
    
    print("\n" + "-"*80)
    print("A. LABEL ENCODING (15 variables)")
    print("-"*80)
    print(f"  Nombre de variables : {X_train_label.shape[1]}")
    print(f"  Meilleur algorithme (brutes) : {best_name_label_raw}")
    print(f"  AUC : {results_label_raw[best_name_label_raw]['auc'][0]:.4f} ± {results_label_raw[best_name_label_raw]['auc'][1]:.4f}")
    print(f"\n  Meilleur algorithme (normalisées) : {best_name_label_norm}")
    print(f"  AUC : {results_label_norm[best_name_label_norm]['auc'][0]:.4f} ± {results_label_norm[best_name_label_norm]['auc'][1]:.4f}")
    
    print("\n" + "-"*80)
    print(f"B. ONE-HOT ENCODING ({X_train_onehot.shape[1]} variables)")
    print("-"*80)
    print(f"  Nombre de variables : {X_train_onehot.shape[1]}")
    print(f"  Meilleur algorithme (brutes) : {best_name_onehot_raw}")
    print(f"  AUC : {results_onehot_raw[best_name_onehot_raw]['auc'][0]:.4f} ± {results_onehot_raw[best_name_onehot_raw]['auc'][1]:.4f}")
    print(f"\n  Meilleur algorithme (normalisées) : {best_name_onehot_norm}")
    print(f"  AUC : {results_onehot_norm[best_name_onehot_norm]['auc'][0]:.4f} ± {results_onehot_norm[best_name_onehot_norm]['auc'][1]:.4f}")
    
    print("\n" + "="*80)
    
    # Comparaison détaillée pour algorithmes clés
    print("\nComparaison détaillée (AUC normalisées) - Label vs One-Hot :")
    print(f"\n{'Algorithme':<20} | {'Label (15 var)':<15} | {'One-Hot (~50 var)':<18} | {'Gain':<10}")
    print("-" * 75)
    
    for algo in ['CART', 'KNN', 'MLP', 'AdaBoost', 'RandomForest', 'Bagging', 'XGBoost']:
        if algo in results_label_norm and algo in results_onehot_norm:
            auc_label = results_label_norm[algo]['auc'][0]
            auc_onehot = results_onehot_norm[algo]['auc'][0]
            gain = ((auc_onehot - auc_label) / auc_label) * 100 if auc_label > 0 else 0
            
            # Indicateur de gain/perte
            indicator = "⬆️" if gain > 1 else "⬇️" if gain < -1 else "➡️"
            
            print(f"{algo:<20} | {auc_label:.4f}          | {auc_onehot:.4f}            | {indicator} {gain:+.2f}%")
    
    print("\n" + "="*80)
    print("\nConclusion :")
    print("  ⬆️ = Amélioration significative (> +1%)")
    print("  ⬇️ = Dégradation significative (< -1%)")
    print("  ➡️ = Stabilité (variation < ±1%)")
    print("="*80)


def identify_column_types(X, col_num, col_cat):
    """
    Analyse et affiche les types de colonnes (numériques vs catégorielles).
    
    Paramètres :
    - X : tableau numpy des données complètes
    - col_num : liste des indices des colonnes numériques
    - col_cat : liste des indices des colonnes catégorielles
    
    Retourne :
    - dict avec informations sur les colonnes et valeurs manquantes
    """
    print("Shape des données complètes :", X.shape)
    print("Nombre d'instances :", X.shape[0])
    print("Nombre de variables :", X.shape[1])
    
    print(f"\nVariables numériques (indices) : {col_num}")
    print(f"Variables catégorielles (indices) : {col_cat}")
    
    # Analyser les valeurs manquantes
    missing_count = np.sum(X == '?')
    missing_percent = (missing_count / X.size) * 100
    print(f"\nNombre total de '?' : {missing_count}")
    print(f"Pourcentage de valeurs manquantes : {missing_percent:.2f}%")
    
    return {
        'shape': X.shape,
        'col_num': col_num,
        'col_cat': col_cat,
        'missing_count': missing_count,
        'missing_percent': missing_percent
    }


def impute_categorical_variables(X, col_cat, verbose=True):
    """
    Analyse et affiche les types de colonnes (numériques vs catégorielles).
    
    Paramètres :
    - X : tableau numpy des données complètes
    - col_num : liste des indices des colonnes numériques
    - col_cat : liste des indices des colonnes catégorielles
    
    Retourne :
    - dict avec informations sur les colonnes et valeurs manquantes
    """
    print("Shape des données complètes :", X.shape)
    print("Nombre d'instances :", X.shape[0])
    print("Nombre de variables :", X.shape[1])
    
    print(f"\nVariables numériques (indices) : {col_num}")
    print(f"Variables catégorielles (indices) : {col_cat}")
    
    # Analyser les valeurs manquantes
    missing_count = np.sum(X == '?')
    missing_percent = (missing_count / X.size) * 100
    print(f"\nNombre total de '?' : {missing_count}")
    print(f"Pourcentage de valeurs manquantes : {missing_percent:.2f}%")
    
    return {
        'shape': X.shape,
        'col_num': col_num,
        'col_cat': col_cat,
        'missing_count': missing_count,
        'missing_percent': missing_percent
    }


def impute_categorical_variables(X, col_cat, verbose=True):
    """
    Impute les valeurs manquantes des variables catégorielles.
    
    Stratégie : 
    1. Encodage des modalités en codes numériques
    2. Imputation par la valeur la plus fréquente (most_frequent)
    
    Paramètres :
    - X : tableau numpy complet
    - col_cat : liste des indices des colonnes catégorielles
    - verbose : afficher les détails (défaut=True)
    
    Retourne :
    - X_cat_imputed : tableau numpy avec variables catégorielles imputées et encodées
    """
    from sklearn.impute import SimpleImputer
    
    # Extraire les colonnes catégorielles
    X_cat = np.copy(X[:, col_cat])
    
    if verbose:
        print("Shape des variables catégorielles :", X_cat.shape)
        print("\nAperçu des données catégorielles (5 premières lignes) :")
        print(X_cat[:5])
    
    # Transformer les valeurs catégorielles en codes numériques
    X_cat_encoded = np.zeros_like(X_cat, dtype=float)
    
    for col_id in range(X_cat.shape[1]):
        unique_val, val_idx = np.unique(X_cat[:, col_id], return_inverse=True)
        X_cat_encoded[:, col_id] = val_idx
        
        # Afficher les mappings pour les premières colonnes
        if verbose and col_id < 3:
            print(f"\nColonne catégorielle {col_cat[col_id]} - Mapping :")
            for i, val in enumerate(unique_val):
                count = np.sum(val_idx == i)
                print(f"  '{val}' -> {i} ({count} occurrences)")
    
    # Identifier quelle valeur correspond à '?'
    if verbose:
        print("\n--- Imputation des valeurs manquantes ---")
        print("Recherche de l'encodage de '?' dans chaque colonne...")
    
    missing_values_map = {}
    for col_id in range(X_cat.shape[1]):
        unique_val = np.unique(X_cat[:, col_id])
        if '?' in unique_val:
            missing_idx = np.where(unique_val == '?')[0][0]
            missing_values_map[col_id] = missing_idx
            if verbose:
                print(f"  Colonne {col_cat[col_id]}: '?' encodé comme {missing_idx}")
    
    # Imputation colonne par colonne
    X_cat_imputed = np.copy(X_cat_encoded)
    
    for col_id in range(X_cat.shape[1]):
        if col_id in missing_values_map:
            missing_val = missing_values_map[col_id]
            col_data = X_cat_encoded[:, col_id].reshape(-1, 1)
            
            # Imputer avec most_frequent
            imp = SimpleImputer(missing_values=missing_val, strategy='most_frequent')
            col_imputed = imp.fit_transform(col_data)
            X_cat_imputed[:, col_id] = col_imputed.ravel()
    
    if verbose:
        print(f"\n✓ Variables catégorielles imputées : shape = {X_cat_imputed.shape}")
        print(f"  Valeurs manquantes restantes : {np.sum(np.isnan(X_cat_imputed))}")
    
    return X_cat_imputed


def impute_numerical_variables(X, col_num, verbose=True):
    """
    Impute les valeurs manquantes des variables numériques.
    
    Stratégie : 
    1. Remplacement des '?' par np.nan
    2. Imputation par la moyenne (mean)
    
    Paramètres :
    - X : tableau numpy complet
    - col_num : liste des indices des colonnes numériques
    - verbose : afficher les détails (défaut=True)
    
    Retourne :
    - X_num_imputed : tableau numpy avec variables numériques imputées
    - imputer : objet SimpleImputer fitted (pour transformer de nouvelles données)
    """
    from sklearn.impute import SimpleImputer
    
    # Extraire les colonnes numériques
    X_num = np.copy(X[:, col_num])
    
    if verbose:
        print("Shape des variables numériques :", X_num.shape)
        print("\nAperçu des données numériques (5 premières lignes) :")
        print(X_num[:5])
    
    # Remplacer '?' par NaN
    X_num = X_num.astype(str)
    X_num[X_num == '?'] = np.nan
    X_num = X_num.astype(float)
    
    # Compter les valeurs manquantes par colonne
    if verbose:
        print("\nValeurs manquantes par colonne numérique :")
        for i, col_idx in enumerate(col_num):
            missing = np.sum(np.isnan(X_num[:, i]))
            total = X_num.shape[0]
            print(f"  Colonne {col_idx} : {missing} valeurs manquantes ({missing/total*100:.1f}%)")
    
    # Imputation avec la stratégie 'mean'
    imp_num = SimpleImputer(missing_values=np.nan, strategy='mean')
    X_num_imputed = imp_num.fit_transform(X_num)
    
    if verbose:
        print(f"\n✓ Variables numériques imputées : shape = {X_num_imputed.shape}")
        print(f"  Valeurs manquantes restantes : {np.sum(np.isnan(X_num_imputed))}")
        
        print("\nMoyennes calculées pour l'imputation :")
        for i, col_idx in enumerate(col_num):
            mean_val = imp_num.statistics_[i]
            print(f"  Colonne {col_idx} : {mean_val:.4f}")
    
    return X_num_imputed, imp_num


def reconstruct_complete_dataset(X_num_imputed, X_cat_imputed, X_shape, col_num, col_cat, verbose=True):
    """
    Reconstruit le dataset complet en combinant variables numériques et catégorielles.
    
    Paramètres :
    - X_num_imputed : variables numériques après imputation
    - X_cat_imputed : variables catégorielles après imputation
    - X_shape : shape du dataset original
    - col_num : indices des colonnes numériques
    - col_cat : indices des colonnes catégorielles
    - verbose : afficher les détails
    
    Retourne :
    - X_complete : dataset complet avec toutes les variables imputées
    """
    X_complete = np.zeros(X_shape, dtype=float)
    
    # Remplir les colonnes numériques
    for i, col_idx in enumerate(col_num):
        X_complete[:, col_idx] = X_num_imputed[:, i]
    
    # Remplir les colonnes catégorielles
    for i, col_idx in enumerate(col_cat):
        X_complete[:, col_idx] = X_cat_imputed[:, i]
    
    if verbose:
        print("✓ Dataset complet reconstruit")
        print(f"  Shape : {X_complete.shape}")
        print(f"  Valeurs manquantes restantes : {np.sum(np.isnan(X_complete))}")
        
        print("\n--- Aperçu du dataset imputé (5 premières lignes) ---")
        print("Variables numériques (colonnes", col_num, ") :")
        print(X_complete[:5, col_num])
        print("\nVariables catégorielles encodées (colonnes", col_cat, ") :")
        print(X_complete[:5, col_cat])
    
    return X_complete


def process_heterogeneous_data_with_imputation(X, y, col_num, col_cat, verbose=True):
    """
    Pipeline complet de traitement des données hétérogènes avec imputation.
    
    Cette fonction orchestre :
    1. Analyse des types de colonnes
    2. Imputation des variables catégorielles
    3. Imputation des variables numériques
    4. Reconstruction du dataset complet
    5. Binarisation de la variable cible
    
    Paramètres :
    - X : tableau numpy des données (n_samples, n_features)
    - y : tableau numpy de la variable cible
    - col_num : liste des indices des colonnes numériques
    - col_cat : liste des indices des colonnes catégorielles
    - verbose : afficher les étapes (défaut=True)
    
    Retourne :
    - X_complete : dataset complet imputé
    - y_bin : variable cible binarisée (+ -> 1, - -> 0)
    - info : dict avec métadonnées du traitement
    """
    if verbose:
        print("="*80)
        print("TRAITEMENT DES DONNÉES HÉTÉROGÈNES AVEC IMPUTATION")
        print("="*80)
    
    # Étape 1 : Analyse
    if verbose:
        print("\n--- ÉTAPE 1 : Analyse des colonnes ---")
    info = identify_column_types(X, col_num, col_cat)
    
    # Étape 2 : Imputation catégorielles
    if verbose:
        print("\n--- ÉTAPE 2 : Imputation des variables catégorielles ---")
    X_cat_imputed = impute_categorical_variables(X, col_cat, verbose)
    
    # Étape 3 : Imputation numériques
    if verbose:
        print("\n--- ÉTAPE 3 : Imputation des variables numériques ---")
    X_num_imputed, imp_num = impute_numerical_variables(X, col_num, verbose)
    
    # Étape 4 : Reconstruction
    if verbose:
        print("\n--- ÉTAPE 4 : Reconstruction du dataset complet ---")
    X_complete = reconstruct_complete_dataset(
        X_num_imputed, X_cat_imputed, X.shape, col_num, col_cat, verbose
    )
    
    # Étape 5 : Binarisation de la cible
    y_bin = np.where(y == "+", 1, 0)
    
    if verbose:
        print(f"\n✓ Variable cible binarisée")
        print(f"  Shape : {y_bin.shape}")
        print(f"  Distribution : {dict(zip(*np.unique(y_bin, return_counts=True)))}")
        print("\n" + "="*80)
    
    info['imputer_num'] = imp_num
    info['n_features'] = X_complete.shape[1]
    
    return X_complete, y_bin, info


def encode_categorical_with_onehot(X, col_cat, verbose=True):
    """
    Encode les variables catégorielles avec One-Hot Encoding.
    
    Transforme chaque variable catégorielle avec m modalités en m variables binaires.
    
    Paramètres :
    - X : tableau numpy complet
    - col_cat : liste des indices des colonnes catégorielles
    - verbose : afficher les détails (défaut=True)
    
    Retourne :
    - X_cat_onehot : tableau numpy avec variables catégorielles en One-Hot
    - encoder : objet OneHotEncoder fitted (pour transformer de nouvelles données)
    """
    from sklearn.preprocessing import OneHotEncoder
    
    # Extraire les colonnes catégorielles
    X_cat = X[:, col_cat]
    
    if verbose:
        print("Shape des variables catégorielles brutes :", X_cat.shape)
        print("\nAperçu des données catégorielles (5 premières lignes) :")
        print(X_cat[:5])
    
    # Remplacer les '?' par une valeur spéciale 'missing'
    X_cat = X_cat.astype(str)
    X_cat[X_cat == '?'] = 'missing'
    
    # One-Hot Encoding
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    X_cat_onehot = encoder.fit_transform(X_cat)
    
    if verbose:
        print(f"\n✓ One-Hot Encoding appliqué")
        print(f"  Shape avant : {X_cat.shape}")
        print(f"  Shape après : {X_cat_onehot.shape}")
        print(f"  Nombre de modalités encodées : {X_cat_onehot.shape[1]}")
        
        # Afficher le nombre de modalités par variable
        print("\nNombre de modalités par variable catégorielle :")
        feature_names = encoder.get_feature_names_out([f"Cat{i}" for i in range(len(col_cat))])
        categories_per_var = [len(cat) for cat in encoder.categories_]
        for i, (col_idx, n_cat) in enumerate(zip(col_cat, categories_per_var)):
            print(f"  Variable {col_idx} : {n_cat} modalités")
    
    return X_cat_onehot, encoder


def process_heterogeneous_data_with_onehot(X, y, col_num, col_cat, verbose=True):
    """
    Pipeline complet avec One-Hot Encoding pour les variables catégorielles.
    
    Cette fonction orchestre :
    1. Analyse des types de colonnes
    2. One-Hot Encoding des variables catégorielles
    3. Imputation des variables numériques
    4. Concaténation des variables numériques et catégorielles encodées
    5. Binarisation de la variable cible
    
    Paramètres :
    - X : tableau numpy des données (n_samples, n_features)
    - y : tableau numpy de la variable cible
    - col_num : liste des indices des colonnes numériques
    - col_cat : liste des indices des colonnes catégorielles
    - verbose : afficher les étapes (défaut=True)
    
    Retourne :
    - X_complete : dataset avec variables numériques + catégorielles en One-Hot
    - y_bin : variable cible binarisée (+ -> 1, - -> 0)
    - info : dict avec métadonnées du traitement
    """
    if verbose:
        print("="*80)
        print("TRAITEMENT AVEC ONE-HOT ENCODING")
        print("="*80)
    
    # Étape 1 : Analyse
    if verbose:
        print("\n--- ÉTAPE 1 : Analyse des colonnes ---")
    info = identify_column_types(X, col_num, col_cat)
    
    # Étape 2 : One-Hot Encoding des catégorielles
    if verbose:
        print("\n--- ÉTAPE 2 : One-Hot Encoding des variables catégorielles ---")
    X_cat_onehot, encoder_cat = encode_categorical_with_onehot(X, col_cat, verbose)
    
    # Étape 3 : Imputation des numériques
    if verbose:
        print("\n--- ÉTAPE 3 : Imputation des variables numériques ---")
    X_num_imputed, imp_num = impute_numerical_variables(X, col_num, verbose)
    
    # Étape 4 : Concaténation
    if verbose:
        print("\n--- ÉTAPE 4 : Concaténation des variables ---")
    X_complete = np.hstack([X_num_imputed, X_cat_onehot])
    
    if verbose:
        print(f"✓ Dataset complet créé")
        print(f"  Variables numériques : {X_num_imputed.shape[1]}")
        print(f"  Variables catégorielles (One-Hot) : {X_cat_onehot.shape[1]}")
        print(f"  Total : {X_complete.shape[1]} variables")
        print(f"  Shape finale : {X_complete.shape}")
    
    # Étape 5 : Binarisation de la cible
    y_bin = np.where(y == "+", 1, 0)
    
    if verbose:
        print(f"\n✓ Variable cible binarisée")
        print(f"  Shape : {y_bin.shape}")
        print(f"  Distribution : {dict(zip(*np.unique(y_bin, return_counts=True)))}")
        print("\n" + "="*80)
    
    info['encoder_cat'] = encoder_cat
    info['imputer_num'] = imp_num
    info['n_features_num'] = X_num_imputed.shape[1]
    info['n_features_cat_onehot'] = X_cat_onehot.shape[1]
    info['n_features_total'] = X_complete.shape[1]
    
    return X_complete, y_bin, info


def build_optimal_dataset(X, y, col_num, col_cat, normalize=True, verbose=True):
    """
    Construit le jeu de données optimal en combinant :
    1. One-Hot Encoding pour les variables catégorielles
    2. Normalisation (StandardScaler) pour les variables numériques
    3. Concaténation des deux
    
    Cette fonction prépare les données pour obtenir les meilleures performances.
    
    Paramètres :
    - X : tableau numpy des données (n_samples, n_features)
    - y : tableau numpy de la variable cible
    - col_num : liste des indices des colonnes numériques
    - col_cat : liste des indices des colonnes catégorielles
    - normalize : appliquer StandardScaler sur les numériques (défaut=True)
    - verbose : afficher les étapes (défaut=True)
    
    Retourne :
    - X_optimal : dataset optimal (num normalisées + cat One-Hot)
    - y_bin : variable cible binarisée (+ -> 1, - -> 0)
    - transformers : dict contenant les transformers (scaler, encoder, imputer)
    """
    from sklearn.preprocessing import StandardScaler
    
    if verbose:
        print("="*80)
        print("CONSTRUCTION DU JEU DE DONNÉES OPTIMAL")
        print("="*80)
        print("\nStratégie :")
        print("  1. One-Hot Encoding → Variables catégorielles")
        print("  2. Imputation + Normalisation → Variables numériques")
        print("  3. Concaténation → Jeu de données final")
        print("="*80)
    
    # Étape 1 : One-Hot Encoding des catégorielles
    if verbose:
        print("\n--- ÉTAPE 1 : One-Hot Encoding des variables catégorielles ---")
    X_cat = X[:, col_cat]
    X_cat = X_cat.astype(str)
    X_cat[X_cat == '?'] = 'missing'
    
    from sklearn.preprocessing import OneHotEncoder
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    X_cat_onehot = encoder.fit_transform(X_cat)
    
    if verbose:
        print(f"✓ One-Hot Encoding appliqué")
        print(f"  Variables catégorielles : {len(col_cat)}")
        print(f"  Colonnes après encoding : {X_cat_onehot.shape[1]}")
    
    # Étape 2 : Imputation des numériques
    if verbose:
        print("\n--- ÉTAPE 2 : Imputation des variables numériques ---")
    X_num = X[:, col_num].astype(str)
    X_num[X_num == '?'] = 'nan'
    X_num = X_num.astype(float)
    
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy='mean')
    X_num_imputed = imputer.fit_transform(X_num)
    
    if verbose:
        print(f"✓ Imputation par la moyenne appliquée")
        print(f"  Variables numériques : {len(col_num)}")
    
    # Étape 3 : Normalisation (optionnelle)
    scaler = None
    if normalize:
        if verbose:
            print("\n--- ÉTAPE 3 : Normalisation des variables numériques ---")
        scaler = StandardScaler()
        X_num_scaled = scaler.fit_transform(X_num_imputed)
        if verbose:
            print(f"✓ StandardScaler appliqué (μ=0, σ=1)")
            print(f"  Moyennes : {X_num_scaled.mean(axis=0)[:3]}... (≈ 0)")
            print(f"  Écarts-types : {X_num_scaled.std(axis=0)[:3]}... (≈ 1)")
    else:
        X_num_scaled = X_num_imputed
        if verbose:
            print("\n--- ÉTAPE 3 : Normalisation désactivée ---")
    
    # Étape 4 : Concaténation
    if verbose:
        print("\n--- ÉTAPE 4 : Concaténation finale ---")
    X_optimal = np.hstack([X_num_scaled, X_cat_onehot])
    
    if verbose:
        print(f"✓ Dataset optimal créé")
        print(f"  Variables numériques (normalisées) : {X_num_scaled.shape[1]}")
        print(f"  Variables catégorielles (One-Hot) : {X_cat_onehot.shape[1]}")
        print(f"  Total : {X_optimal.shape[1]} variables")
        print(f"  Shape finale : {X_optimal.shape}")
    
    # Étape 5 : Binarisation de la cible
    y_bin = np.where(y == "+", 1, 0)
    
    if verbose:
        print(f"\n✓ Variable cible binarisée : {dict(zip(*np.unique(y_bin, return_counts=True)))}")
        print("="*80)
    
    # Retourner les transformers pour appliquer sur test set
    transformers = {
        'encoder': encoder,
        'imputer': imputer,
        'scaler': scaler,
        'col_num': col_num,
        'col_cat': col_cat
    }
    
    return X_optimal, y_bin, transformers


def compare_6var_vs_15var(results_6_raw, results_6_norm, results_15_raw, results_15_norm,
                          best_name_6_raw, best_name_6_norm, best_name_15_raw, best_name_15_norm,
                          X_train_6, X_test_6, X_train_15, X_test_15):
    """
    Compare les résultats obtenus avec 6 variables vs 15 variables.
    
    Paramètres :
    - results_X_Y : dictionnaires de résultats de run_classifiers_cv
    - best_name_X_Y : noms des meilleurs algorithmes
    - X_train/test_6 : jeux de données 6 variables
    - X_train/test_15 : jeux de données 15 variables
    
    Affiche :
    - Synthèse comparative détaillée
    - Tableau de gains par algorithme
    """
    print("\n" + "="*80)
    print("SYNTHÈSE - COMPARAISON : 6 VARIABLES vs 15 VARIABLES (avec imputation)")
    print("="*80)
    
    print("\n" + "-"*80)
    print("A. CONFIGURATION : 6 variables numériques (sans valeurs manquantes)")
    print("-"*80)
    print(f"  Instances : {X_train_6.shape[0]} train, {X_test_6.shape[0]} test")
    print(f"  Meilleur algorithme (brutes) : {best_name_6_raw}")
    print(f"  AUC : {results_6_raw[best_name_6_raw]['auc'][0]:.4f} ± {results_6_raw[best_name_6_raw]['auc'][1]:.4f}")
    print(f"\n  Meilleur algorithme (normalisées) : {best_name_6_norm}")
    print(f"  AUC : {results_6_norm[best_name_6_norm]['auc'][0]:.4f} ± {results_6_norm[best_name_6_norm]['auc'][1]:.4f}")
    
    print("\n" + "-"*80)
    print("B. CONFIGURATION : 15 variables (6 num + 9 cat encodées, avec imputation)")
    print("-"*80)
    print(f"  Instances : {X_train_15.shape[0]} train, {X_test_15.shape[0]} test")
    print(f"  Meilleur algorithme (brutes) : {best_name_15_raw}")
    print(f"  AUC : {results_15_raw[best_name_15_raw]['auc'][0]:.4f} ± {results_15_raw[best_name_15_raw]['auc'][1]:.4f}")
    print(f"\n  Meilleur algorithme (normalisées) : {best_name_15_norm}")
    print(f"  AUC : {results_15_norm[best_name_15_norm]['auc'][0]:.4f} ± {results_15_norm[best_name_15_norm]['auc'][1]:.4f}")
    
    print("\n" + "="*80)
    
    # Comparaison détaillée pour quelques algorithmes clés
    print("\nComparaison détaillée (AUC) pour algorithmes clés :")
    print(f"\n{'Algorithme':<20} | {'6 var (norm)':<15} | {'15 var (norm)':<15} | {'Gain':<10}")
    print("-" * 70)
    
    for algo in ['CART', 'KNN', 'MLP', 'AdaBoost', 'RandomForest']:
        if algo in results_6_norm and algo in results_15_norm:
            auc_6 = results_6_norm[algo]['auc'][0]
            auc_15 = results_15_norm[algo]['auc'][0]
            gain = ((auc_15 - auc_6) / auc_6) * 100 if auc_6 > 0 else 0
            print(f"{algo:<20} | {auc_6:.4f}          | {auc_15:.4f}          | {gain:+.2f}%")
    
    print("\n" + "="*80)
