import pandas as pd

# 1. Charger le fichier Excel
data = pd.read_excel("data/dataset_customer_churn.xlsx")

# 2. Afficher les 5 premières lignes
print("===== LES 5 PREMIÈRES LIGNES =====")
print(data.head())

# 3. Afficher les informations des colonnes
print("\n===== INFORMATIONS DU DATASET =====")
data.info()

# 4. Afficher les statistiques
print("\n===== STATISTIQUES DES DONNÉES =====")
print(data.describe())

# 5. Vérifier les valeurs manquantes
print("\n===== VALEURS MANQUANTES =====")
print(data.isnull().sum())

# 6. Vérifier les doublons
print("\n===== DOUBLONS =====")
print("Nombre de doublons :", data.duplicated().sum())

# 7. Analyser le départ des clients
print("\n===== RÉPARTITION DES CLIENTS =====")
print(data["depart"].value_counts())

# 8. Pourcentage des clients
print("\n===== POURCENTAGE DES CLIENTS =====")
print(data["depart"].value_counts(normalize=True) * 100)