import joblib

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.preprocessing import prepare_data


# 1. Préparer les données
X_train, X_test, y_train, y_test, preprocessor = prepare_data()


# 2. Créer le modèle
model = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])


# 3. Entraîner le modèle
model.fit(X_train, y_train)


# 4. Calculer les prédictions
y_pred = model.predict(X_test)


# 5. Évaluer le modèle
accuracy = model.score(X_test, y_test)

print("Entraînement terminé !")
print("Accuracy :", accuracy)


# 6. Sauvegarder le modèle
joblib.dump(model, "models/logistic_regression.pkl")

print("Modèle sauvegardé dans models/logistic_regression.pkl")