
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
    # Convertir en array numpy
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
    
    # Probabilités
    probas = pipe.predict_proba(X)[0]
    
    return {
        "prediction": int(prediction),
        "probabilite_classe_0": round(float(probas[0]), 4),
        "probabilite_classe_1": round(float(probas[1]), 4)
    }

def evaluate_classifier_auc_only(name, clf, X_train, X_test, y_train, y_test, positive=1):
    """
    Version spéciale pour la question Credit Scoring :
    - Affiche accuracy, précision, rappel
    - Affiche matrice de confusion
    - Calcule et trace la courbe ROC
    - Score final = AUC
    """
    # Entraînement
    clf.fit(X_train, y_train)

    # Prédiction brute
    y_pred = clf.predict(X_test)

    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred, labels=[0, positive])

    # Métriques basiques
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=positive, zero_division=0)
    rec = recall_score(y_test, y_pred, pos_label=positive, zero_division=0)

    print(f"\n=== {name} ===")
    print("Matrice de confusion :")
    print(cm)
    print(f"Accuracy : {acc:.4f}")
    print(f"Précision : {prec:.4f}")
    print(f"Rappel    : {rec:.4f}")

    # ---- Calcul AUC ----
    y_score = clf.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_score, pos_label=positive)
    auc_score = auc(fpr, tpr)

    print(f"AUC : {auc_score:.4f}")

    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc_score:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title(f"ROC - {name}")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Le score final utilisé = AUC
    return auc_score
