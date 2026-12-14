
import pandas as pd

# Load dataset
df = pd.read_csv("data/breast_cancer_data.csv")

# Separate features and diagnosis
X = df.drop(columns=["diagnosis", "diagnosis_name"])

# Select 5 records from each class
malignant = df[df["diagnosis"] == 0].drop(
    columns=["diagnosis", "diagnosis_name"]
).head(5)

benign = df[df["diagnosis"] == 1].drop(
    columns=["diagnosis", "diagnosis_name"]
).head(5)

# Combine both classes
test_data = pd.concat([malignant, benign])

# Save test CSV
test_data.to_csv("data/test_input.csv", index=False)

print("Balanced test CSV created successfully!")
print("Total records:", len(test_data))

