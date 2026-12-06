
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def prepare_data():

    # 1. Charger les données
    df = pd.read_csv("data/clients.csv")

    # 2. Supprimer l'identifiant
    df = df.drop(columns=["client_id"])

    # 3. Séparer X et y
    X = df.drop(columns=["depart"])
    y = df["depart"]

    # 4. Définir les colonnes
    numeric_features = [
        "anciennete_mois",
        "depenses_mensuelles_dh",
        "reclamations",
        "retards_paiement_12m",
        "utilisation_data_gb"
    ]

    categorical_features = ["type_contrat"]

    # 5. Prétraitement numérique
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    # 6. Prétraitement catégoriel
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # 7. Combiner les transformations
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    # 8. Diviser les données
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test, preprocessor
