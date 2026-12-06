
import joblib
import pandas as pd


# 1. Charger le modèle entraîné
model = joblib.load("models/logistic_regression.pkl")


# 2. Saisir les informations du nouveau client
print("========== PRÉDICTION DU DÉPART CLIENT ==========")

anciennete = int(input("Ancienneté (mois) : "))
depenses = float(input("Dépenses mensuelles (DH) : "))
reclamations = int(input("Nombre de réclamations : "))
retards = int(input("Retards de paiement : "))
utilisation = float(input("Utilisation Data (GB) : "))
contrat = input("Type de contrat : ")


# 3. Créer un DataFrame
client = pd.DataFrame([{
    "anciennete_mois": anciennete,
    "depenses_mensuelles_dh": depenses,
    "reclamations": reclamations,
    "retards_paiement_12m": retards,
    "utilisation_data_gb": utilisation,
    "type_contrat": contrat
}])


# 4. Effectuer la prédiction
prediction = model.predict(client)


# 5. Afficher le résultat
print("\n========== RÉSULTAT ==========")

if prediction[0] == 1:
    print("Le client risque de quitter l'entreprise.")
else:
    print("Le client va rester dans l'entreprise.")


# 6. Afficher les probabilités
probability = model.predict_proba(client)

print("\nProbabilité de rester :",
      round(probability[0][0] * 100, 2), "%")

print("Probabilité de partir :",
      round(probability[0][1] * 100, 2), "%")
