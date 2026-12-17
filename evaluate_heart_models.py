
# ==========================================
# HEART DISEASE - MODEL EVALUATION
# ==========================================

import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

# 1. Create results folder
Path("results").mkdir(exist_ok=True)

# 2. Load heart disease dataset
df = pd.read_csv("data/heart_disease_data.csv")

print("Heart Disease Dataset Loaded!")

# 3. Separate features and target
X = df.drop(columns=["target"])
y = df["target"]

# Convert original Cleveland target (0-4)
# into binary classification (0 or 1), if needed
if y.nunique() > 2:
    y = (y > 0).astype(int)

print("Dataset shape:", df.shape)

# 4. Split dataset (same settings as training)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Testing samples:", len(X_test))

# 5. Load trained heart disease models
models = {
    "Logistic Regression": "models/heart_disease/logistic_regression.pkl",
    "Random Forest": "models/heart_disease/random_forest.pkl",
    "SVM": "models/heart_disease/svm.pkl",
    "XGBoost": "models/heart_disease/xgboost.pkl"
}

# 6. Evaluate each model
results = []

for name, path in models.items():

    print("\nEvaluating:", name)

    model = joblib.load(path)

    # Predict test data
    predictions = model.predict(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )

    # Display evaluation results
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    # 7. Generate confusion matrix
    cm = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=sorted(y.unique())
    )

    display.plot(cmap="Blues")

    plt.title(name + " - Heart Disease Confusion Matrix")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        f"results/heart_{filename}_confusion_matrix.png"
    )

    plt.close()

    # 8. Store evaluation metrics
    results.append({
        "Model": name,
        "Accuracy": round(accuracy * 100, 2),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1 Score": round(f1, 4)
    })

# 9. Compare all models
results_df = pd.DataFrame(results)

print("\n========== HEART DISEASE MODEL EVALUATION ==========")
print(results_df.to_string(index=False))

# 10. Save evaluation results
results_df.to_csv(
    "results/heart_disease_model_evaluation.csv",
    index=False
)

print("\nHeart Disease Evaluation Completed Successfully!")
print("Results saved in the results folder.")
