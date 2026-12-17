
import pandas as pd

columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

df = pd.read_csv(
    "data/heart_disease_raw.data",
    header=None,
    names=columns,
    na_values="?"
)

# Remove rows with missing values
df = df.dropna()

# Convert disease severity into binary classification
df["target"] = (df["target"] > 0).astype(int)

# Save cleaned dataset
df.to_csv("data/heart_disease_data.csv", index=False)

print("Heart disease dataset prepared!")
print(df.head())
print("Dataset shape:", df.shape)
