
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from xgboost import XGBClassifier

# Load processed dataset
df = pd.read_csv("data/diabetes_processed.csv")

# Separate features and target
X = df.drop("class", axis=1)
y = df["class"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create model folder
os.makedirs("models/diabetes", exist_ok=True)

# Define models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC())
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    ),

    "XGBoost": XGBClassifier(
        eval_metric="logloss",
        random_state=42
    )
}

results = []

# Train and evaluate models
for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions) * 100

    results.append({
        "Model": name,
        "Accuracy": round(accuracy, 2)
    })

    filename = name.lower().replace(" ", "_")

    joblib.dump(
        model,
        f"models/diabetes/{filename}.pkl"
    )

    print(f"{name}: {accuracy:.2f}%")

# Save model comparison
results_df = pd.DataFrame(results)

os.makedirs("results", exist_ok=True)

results_df.to_csv(
    "results/diabetes_model_comparison.csv",
    index=False
)

print("\nAll Diabetes Models Trained Successfully!")
print(results_df)
print("\nModels saved in models/diabetes/")
