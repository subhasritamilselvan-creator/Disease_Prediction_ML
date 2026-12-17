
# ==========================================
# HEART DISEASE - MODEL TRAINING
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

# 1. Create model folder
model_dir = Path("models/heart_disease")
model_dir.mkdir(parents=True, exist_ok=True)

# 2. Load heart disease dataset
df = pd.read_csv("data/heart_disease_data.csv")

print("Heart Disease Dataset Loaded!")
print("Dataset shape:", df.shape)

# 3. Separate features and target
X = df.drop(columns=["target"])
y = df["target"]

# Convert original Cleveland target (0-4)
# into binary classification (0 or 1), if needed
if y.nunique() > 2:
    y = (y > 0).astype(int)

print("Features:", X.shape[1])
print("Target distribution:")
print(y.value_counts())

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# 5. Define machine learning models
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

# 6. Train and save models
results = []

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("Accuracy:", round(accuracy * 100, 2), "%")

    filename = name.lower().replace(" ", "_") + ".pkl"

    joblib.dump(model, model_dir / filename)

    results.append({
        "Model": name,
        "Accuracy": round(accuracy * 100, 2)
    })

# 7. Display model comparison
results_df = pd.DataFrame(results)

print("\n===== HEART DISEASE MODEL COMPARISON =====")
print(results_df.to_string(index=False))

# 8. Save comparison results
results_df.to_csv(
    model_dir / "model_comparison.csv",
    index=False
)

print("\nAll Heart Disease models trained successfully!")
print("Models saved in models/heart_disease/")
