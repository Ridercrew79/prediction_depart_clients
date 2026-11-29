import pandas as pd
import joblib

from pathlib import Path


# ==========================================
# 2. Définir les chemins
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "dataset_customer_churn.xlsx"

MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"


# ==========================================
# 3. Charger le modèle
# ==========================================

model = joblib.load(MODEL_PATH)

print("Modèle chargé avec succès !")


# ==========================================
# 4. Récupérer les catégories disponibles
# ==========================================

df = pd.read_excel(DATA_PATH)

categories = df["type_contrat"].dropna().unique()

print("\nTypes de contrat disponibles :")

for categorie in categories:
    print("-", categorie)


# ==========================================
# 5. Saisir les informations du client
# ==========================================

print("\n========== NOUVEAU CLIENT ==========")

anciennete = int(input("Ancienneté en mois : "))

depenses = float(input("Dépenses mensuelles (DH) : "))

reclamations = int(input("Nombre de réclamations : "))

type_contrat = input("Type de contrat : ")

retards = int(input("Retards de paiement sur 12 mois : "))

utilisation = float(input("Utilisation des données (GB) : "))


# ==========================================
# 6. Créer un DataFrame
# ==========================================

nouveau_client = pd.DataFrame([{
    "anciennete_mois": anciennete,
    "depenses_mensuelles_dh": depenses,
    "reclamations": reclamations,
    "type_contrat": type_contrat,
    "retards_paiement_12m": retards,
    "utilisation_data_gb": utilisation
}])


# ==========================================
# 7. Effectuer la prédiction
# ==========================================

prediction = model.predict(nouveau_client)

probabilites = model.predict_proba(nouveau_client)

indice_depart = list(model.classes_).index(1)

probabilite_depart = probabilites[0][indice_depart]


# ==========================================
# 8. Afficher le résultat
# ==========================================

print("\n========== RÉSULTAT DE LA PRÉDICTION ==========")

if prediction[0] == 1:

    print("Attention ! Ce client risque de quitter l'entreprise.")

else:

    print("Ce client ne présente pas de risque de départ selon le modèle.")

print(
    "Probabilité estimée de départ :",
    round(probabilite_depart * 100, 2),
    "%"
)
