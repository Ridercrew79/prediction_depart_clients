import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# 2. Définir les chemins
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "dataset_customer_churn.xlsx"

MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"


# ==========================================
# 3. Charger le dataset
# ==========================================

df = pd.read_excel(DATA_PATH)

df = df.drop_duplicates()
df = df.dropna(subset=["depart"])

X = df.drop(columns=["depart", "client_id"])
y = df["depart"]


# ==========================================
# 4. Diviser les données
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ==========================================
# 5. Charger le modèle entraîné
# ==========================================

model = joblib.load(MODEL_PATH)

print("Modèle chargé avec succès !")


# ==========================================
# 6. Effectuer les prédictions
# ==========================================

y_pred = model.predict(X_test)


# ==========================================
# 7. Calculer les métriques
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred, zero_division=0)

recall = recall_score(y_test, y_pred, zero_division=0)

f1 = f1_score(y_test, y_pred, zero_division=0)


# ==========================================
# 8. Afficher les résultats
# ==========================================

print("\n========== ÉVALUATION DU MODÈLE ==========")

print("Accuracy :", round(accuracy * 100, 2), "%")

print("Precision :", round(precision * 100, 2), "%")

print("Recall :", round(recall * 100, 2), "%")

print("F1-Score :", round(f1 * 100, 2), "%")


# ==========================================
# 9. Matrice de confusion
# ==========================================

print("\nMatrice de confusion :")

print(confusion_matrix(y_test, y_pred))


# ==========================================
# 10. Rapport de classification
# ==========================================

print("\nRapport de classification :")

print(classification_report(y_test, y_pred))