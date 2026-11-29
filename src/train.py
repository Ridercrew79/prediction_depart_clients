# ==========================================
# 1. Importation des bibliothèques
# ==========================================

import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier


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

print("Dataset chargé avec succès !")
print("Dimensions :", df.shape)


# ==========================================
# 4. Nettoyage des données
# ==========================================

df = df.drop_duplicates()

df = df.dropna(subset=["depart"])

print("\nValeurs manquantes :")
print(df.isnull().sum())


# ==========================================
# 5. Séparer X et y
# ==========================================

X = df.drop(columns=["depart", "client_id"])

y = df["depart"]

print("\nDimensions de X :", X.shape)
print("Dimensions de y :", y.shape)


# ==========================================
# 6. Identifier les colonnes
# ==========================================

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_features = X.select_dtypes(
    include=["str", "object", "category", "bool"]
).columns


# ==========================================
# 7. Prétraitement numérique
# ==========================================

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# ==========================================
# 8. Prétraitement catégoriel
# ==========================================

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# ==========================================
# 9. Combiner les prétraitements
# ==========================================

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


# ==========================================
# 10. Diviser les données
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nDonnées d'entraînement :", X_train.shape)
print("Données de test :", X_test.shape)


# ==========================================
# 11. Créer le modèle Random Forest
# ==========================================

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])


# ==========================================
# 12. Entraîner le modèle
# ==========================================

print("\nDébut de l'entraînement...")

model.fit(X_train, y_train)

print("Entraînement terminé avec succès !")


# ==========================================
# 13. Sauvegarder le modèle
# ==========================================

joblib.dump(model, MODEL_PATH)

print("\nModèle sauvegardé avec succès !")
print("Emplacement :", MODEL_PATH)