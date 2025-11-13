import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    accuracy_score,
    roc_curve,
    auc
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

# Classe positive (1 = défaut de paiement dans le contexte crédit scoring)
POSITIVE_CLASS = 1

# ---------------------------------------------------------------------------
# Dictionnaire des modèles utilisés
# ---------------------------------------------------------------------------
models = {
    "DecisionTree": DecisionTreeClassifier(random_state=1),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "MLP": MLPClassifier(hidden_layer_sizes=(50,), max_iter=500, random_state=1),
}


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

    # Critère métier choisi : ici, rappel (important en crédit scoring)
    meilleur_critere = rec   # mettre prec si on veut privilégier la précision
    score_final = (acc + meilleur_critere) / 2

    print(f"\n=== {name} ===")
    print("Matrice de confusion (vrais en lignes, prédits en colonnes) [0, 1]:")
    print(cm)
    print(f"Accuracy : {acc:.4f}")
    print(f"Précision (classe {positive}) : {prec:.4f}")
    print(f"Rappel    (classe {positive}) : {rec:.4f}")
    print(f"Score final ((accuracy + meilleur critère)/2) : {score_final:.4f}")

    # Scores continus pour la courbe ROC (probabilités ou score de décision)
    if hasattr(clf, "predict_proba"):
        y_score = clf.predict_proba(X_test)[:, 1]
    elif hasattr(clf, "decision_function"):
        y_score = clf.decision_function(X_test)
    else:
        # fallback binaire (moins fin, mais évite de planter)
        y_score = y_pred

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

    # ACP ajustée uniquement sur le train (pas de fuite d'information)
    pca = PCA(n_components=n_components)
    pca.fit(X_train_scaled)

    # Projection des données dans l'espace des composantes principales
    X_train_pca = pca.transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    # Concaténation : anciennes features normalisées + nouvelles features ACP
    X_train_new = np.hstack([X_train_scaled, X_train_pca])
    X_test_new = np.hstack([X_test_scaled, X_test_pca])

    return X_train_new, X_test_new
