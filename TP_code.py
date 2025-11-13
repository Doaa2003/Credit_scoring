models = {
    "DecisionTree": DecisionTreeClassifier(random_state=1),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "MLP": MLPClassifier(hidden_layer_sizes=(50,), max_iter=500, random_state=1)
}


def compare_models(models, X_train, X_test, y_train, y_test, positive=1):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)

    # --- Courbe ROC ---
    plt.figure(figsize=(6, 5))

    for name, est in models.items():
        # Accuracy moyenne (CV=5) sur train
        acc_cv = cross_val_score(est, X_train, y_train, cv=cv, scoring="accuracy")
        acc_mean = acc_cv.mean()

        # Fit + prédictions test
        est.fit(X_train, y_train)
        y_pred = est.predict(X_test)

        # Matrice de confusion + précision / rappel
        cm = confusion_matrix(y_test, y_pred, labels=[0, positive])
        prec = precision_score(y_test, y_pred, pos_label=positive, zero_division=0)
        rec = recall_score(y_test, y_pred, pos_label=positive, zero_division=0)
        acc = accuracy_score(y_test, y_pred)

        print(f"\n=== {name} ===")
        print("Matrice de confusion (lignes = vrais, colonnes = prédits) [0, 1]:")
        print(cm)
        print(f"Accuracy (test) : {acc:.4f} | Accuracy CV(5) : {acc_mean:.4f}")
        print(f"Précision (classe {positive}) : {prec:.4f}")
        print(f"Rappel    (classe {positive}) : {rec:.4f}")

        # ROC & AUC
        if hasattr(est, "predict_proba"):
            y_score = est.predict_proba(X_test)[:, 1]
        elif hasattr(est, "decision_function"):
            y_score = est.decision_function(X_test)
        else:
            # fallback binaire
            y_score = y_pred

        fpr, tpr, _ = roc_curve(y_test, y_score, pos_label=positive)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")

    # Diagonale aléatoire
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("FPR (1 - Spécificité)")
    plt.ylabel("TPR (Rappel)")
    plt.title("Courbes ROC (classe positive = 1)")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show()

compare_models(models, X_train, X_test, y_train, y_test, positive=POSITIVE_CLASS)

def run_classifiers_train_test(models, X_train, X_test, y_train, y_test, positive=1):
    best_score = -1
    best_name = None
    best_model = None

    for name, clf in models.items():
        score = evaluate_classifier(name, clf, X_train, X_test, y_train, y_test, positive=positive)
        if score > best_score:
            best_score = score
            best_name = name
            best_model = clf

    print(f"\n>>> Meilleur modèle : {best_name} avec score final = {best_score:.4f}")
    return best_model

