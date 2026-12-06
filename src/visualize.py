
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, roc_curve, auc

from src.preprocessing import prepare_data


# 1. Charger les données
X_train, X_test, y_train, y_test, preprocessor = prepare_data()


# 2. Charger le modèle entraîné
model = joblib.load("models/logistic_regression.pkl")


# 3. Effectuer les prédictions
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]


# ==========================================
# 4. MATRICE DE CONFUSION
# ==========================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Reste", "Part"],
    yticklabels=["Reste", "Part"]
)

plt.title("Matrice de confusion")
plt.xlabel("Prédictions")
plt.ylabel("Valeurs réelles")

plt.tight_layout()
plt.savefig("results/confusion_matrix.png")
plt.show()


# ==========================================
# 5. COURBE ROC
# ==========================================

fpr, tpr, thresholds = roc_curve(y_test, y_proba)

roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 5))

plt.plot(
    fpr,
    tpr,
    label=f"Logistic Regression (AUC = {roc_auc:.2f})"
)

plt.plot([0, 1], [0, 1], linestyle="--")

plt.title("Courbe ROC")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig("results/roc_curve.png")
plt.show()


# ==========================================
# 6. IMPORTANCE DES VARIABLES
# ==========================================

classifier = model.named_steps["classifier"]
preprocessor = model.named_steps["preprocessing"]

feature_names = preprocessor.get_feature_names_out()

coefficients = classifier.coef_[0]

importance = abs(coefficients)

plt.figure(figsize=(10, 6))

plt.barh(feature_names, importance)

plt.title("Importance des variables - Logistic Regression")
plt.xlabel("Valeur absolue des coefficients")
plt.ylabel("Variables")

plt.tight_layout()
plt.savefig("results/feature_importance.png")
plt.show()


print("\nVisualisation terminée !")
