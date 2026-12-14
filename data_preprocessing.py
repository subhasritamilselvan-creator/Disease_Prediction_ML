
# ==========================================
# DISEASE PREDICTION - DATA PREPROCESSING
# ==========================================

import pandas as pd
from sklearn.datasets import load_breast_cancer
from pathlib import Path

# 1. Load the Breast Cancer Wisconsin dataset
print("Loading medical dataset...")

dataset = load_breast_cancer()

# 2. Convert dataset into a DataFrame
df = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

# 3. Add target column
df["diagnosis"] = dataset.target

# 4. Add diagnosis names for understanding
df["diagnosis_name"] = df["diagnosis"].map({
    0: "Malignant",
    1: "Benign"
})

# 5. Display dataset information
print("\nDataset loaded successfully!")

print("\nFirst five records:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

# 6. Check missing values
print("\nMissing values:")
print(df.isnull().sum().sum())

# 7. Check class distribution
print("\nDiagnosis distribution:")
print(df["diagnosis_name"].value_counts())

# 8. Create data folder if it doesn't exist
Path("data").mkdir(exist_ok=True)

# 9. Save dataset
df.to_csv("data/breast_cancer_data.csv", index=False)

print("\nDataset saved successfully!")
print("File location: data/breast_cancer_data.csv")
