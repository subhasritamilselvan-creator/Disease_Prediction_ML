
# ==========================================
# DISEASE PREDICTION - MODEL TRAINING
# ==========================================

import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score

# 1. Create models folder
Path("models").mkdir(exist_ok=True)

# 2. Load dataset
df = pd.read_csv("data/breast_cancer_data.csv")

print("Dataset loaded successfully!")

# 3. Separate features and target
X = df.drop(columns=["diagnosis", "diagnosis_name"])
y = df["diagnosis"]

# 4. Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# 5. Define Machine Learning models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000))
    ]),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(probability=True))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42,
        eval_metric="logloss"
    )
}

# 6. Train and save each model
results = []

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    # Predict test data
    predictions = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, predictions)

    print("Accuracy:", round(accuracy * 100, 2), "%")

    # Save trained model
    filename = name.lower().replace(" ", "_") + ".pkl"

    joblib.dump(model, f"models/{filename}")

    results.append({
        "Model": name,
        "Accuracy": round(accuracy * 100, 2)
    })

# 7. Display comparison
results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# 8. Save results
results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)

print("\nAll models trained successfully!")
print("Trained models saved in models folder.")
