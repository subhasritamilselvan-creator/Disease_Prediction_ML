
import joblib
import numpy as np
import os

model_folder = "models/breast_cancer"

models = [
    "logistic_regression.pkl",
    "svm.pkl",
    "random_forest.pkl",
    "xgboost.pkl"
]

for filename in models:

    path = os.path.join(model_folder, filename)

    try:
        model = joblib.load(path)

        print(f"\n{filename}: Loaded successfully!")

        # Check whether the model can make a prediction
        feature_count = getattr(model, "n_features_in_", None)

        if feature_count is not None:

            feature_names = getattr(model, "feature_names_in_", None)

            if feature_names is not None:
                import pandas as pd
                sample = pd.DataFrame(
                    [np.zeros(feature_count)],
                    columns=feature_names
                )
            else:
                sample = np.zeros((1, feature_count))

            prediction = model.predict(sample)

            print("Prediction:", prediction)
            print("Prediction test: PASSED")

        else:
            print("Model loaded, but feature count unavailable.")

    except Exception as e:
        print(f"{filename}: ERROR - {e}")

print("\nBreast Cancer Model Check Completed!")
