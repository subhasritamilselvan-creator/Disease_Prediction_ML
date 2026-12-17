
import joblib
import os

model_dir = "models/diabetes"

models = [
    "logistic_regression.pkl",
    "random_forest.pkl",
    "svm.pkl",
    "xgboost.pkl"
]

for model_name in models:
    path = os.path.join(model_dir, model_name)

    try:
        model = joblib.load(path)
        print(model_name, "loaded successfully!")
    except Exception as e:
        print(model_name, "Error:", e)
