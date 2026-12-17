
import pandas as pd

# Load diabetes dataset
df = pd.read_csv("data/diabetes_data_upload.csv")

print("Original Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

# Convert Gender into numerical values
df["Gender"] = df["Gender"].map({
    "Male": 1,
    "Female": 0
})

# Convert Yes/No columns into 1/0
for column in df.columns:
    if column not in ["Age", "Gender", "class"]:
        df[column] = df[column].map({
            "Yes": 1,
            "No": 0
        })

# Convert target column
df["class"] = df["class"].map({
    "Positive": 1,
    "Negative": 0
})

# Check for missing values after conversion
print("\nMissing Values:")
print(df.isnull().sum())

# Save processed dataset
df.to_csv("data/diabetes_processed.csv", index=False)

print("\nDiabetes data preprocessing completed!")
print("Processed dataset saved successfully.")
print("\nFinal Dataset Shape:", df.shape)
print(df.head())
