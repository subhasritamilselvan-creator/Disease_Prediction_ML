
# ==========================================
# DISEASE PREDICTION - EXPLORATORY DATA ANALYSIS
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Create graphs folder
Path("graphs").mkdir(exist_ok=True)

# Load medical dataset
df = pd.read_csv("data/breast_cancer_data.csv")

print("Dataset loaded successfully!")
print("\nDataset Information:")
print(df.info())

# Set graph style
sns.set_theme(style="whitegrid")

# ------------------------------------------
# 1. Disease Distribution Bar Graph
# ------------------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="diagnosis_name",
    hue="diagnosis_name",
    order=["Benign", "Malignant"],
    palette="Set2",
    legend=False
)

plt.title("Breast Cancer Diagnosis Distribution")
plt.xlabel("Diagnosis")
plt.ylabel("Number of Patients")

plt.savefig("graphs/disease_distribution.png")
plt.show()
plt.close()

# ------------------------------------------
# 2. Diagnosis Pie Chart
# ------------------------------------------

plt.figure(figsize=(7, 5))

df["diagnosis_name"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Benign vs Malignant Distribution")
plt.ylabel("")

plt.savefig("graphs/diagnosis_pie_chart.png")
plt.show()
plt.close()

# ------------------------------------------
# 3. Correlation Heatmap
# ------------------------------------------

plt.figure(figsize=(14, 10))

correlation = df.select_dtypes(
    include="number"
).corr()

sns.heatmap(
    correlation,
    cmap="coolwarm",
    annot=False
)

plt.title("Medical Features Correlation Heatmap")
plt.tight_layout()

plt.savefig("graphs/correlation_heatmap.png")
plt.show()
plt.close()

# ------------------------------------------
# 4. Feature Distribution Graphs
# ------------------------------------------

features = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area"
]

for feature in features:

    plt.figure(figsize=(7, 5))

    sns.histplot(
        data=df,
        x=feature,
        hue="diagnosis_name",
        kde=True
    )

    plt.title(f"Distribution of {feature}")
    plt.xlabel(feature)
    plt.ylabel("Frequency")

    filename = feature.replace(" ", "_")

    plt.savefig(
        f"graphs/{filename}_distribution.png"
    )

    plt.show()
    plt.close()

# ------------------------------------------
# 5. Final Message
# ------------------------------------------

print("\nEDA completed successfully!")
print("All graphs saved in the graphs folder.")
