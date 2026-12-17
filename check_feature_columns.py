
import pandas as pd

datasets = {
    "Breast Cancer": "data/breast_cancer_data.csv",
    "Heart Disease": "data/heart_disease_data.csv",
    "Diabetes": "data/diabetes_processed.csv"
}

for disease, file_path in datasets.items():

    print("\n==============================")
    print(disease)
    print("==============================")

    df = pd.read_csv(file_path)

    if disease == "Breast Cancer":
        X = df.drop(columns=["diagnosis", "diagnosis_name"])

    elif disease == "Heart Disease":
        X = df.drop(columns=["target"])

    else:
        X = df.drop(columns=["class"])

    print("Number of features:", len(X.columns))
    print("Feature names:")
    print(list(X.columns))
