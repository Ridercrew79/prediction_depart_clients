import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from src.preprocessing import prepare_data


# 1. Charger les données
X_train, X_test, y_train, y_test, scaler = prepare_data()

# 2. Charger le modèle entraîné
model = joblib.load("models/logistic_regression.pkl")

# 3. Effectuer les prédictions
y_pred = model.predict(X_test)

# 4. Évaluer le modèle
print("========== ÉVALUATION DU MODÈLE ==========")

print("Accuracy :", accuracy_score(y_test, y_pred))

print("\nRapport de classification :")
print(classification_report(y_test, y_pred))

print("\nMatrice de confusion :")
print(confusion_matrix(y_test, y_pred))
