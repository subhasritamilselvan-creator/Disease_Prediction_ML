
# ==========================================
# DISEASE PREDICTION SYSTEM
# ==========================================

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# 1. Page configuration
st.set_page_config(
    page_title="Disease Prediction System",
    page_icon="🩺",
    layout="wide"
)

# 2. Application title
st.title("🩺 Disease Prediction System")

st.write(
    "Machine Learning Based Disease Prediction "
    "Using Multiple Classification Algorithms"
)

st.info(
    "This application is an educational demonstration "
    "and is not a substitute for professional medical diagnosis."
)

# 3. Disease configuration
diseases = {
    "Breast Cancer": {
        "data": "data/breast_cancer_data.csv",
        "target": ["diagnosis", "diagnosis_name"],
        "model_dir": "models/breast_cancer"
    },

    "Heart Disease": {
        "data": "data/heart_disease_data.csv",
        "target": ["target"],
        "model_dir": "models/heart_disease"
    },

    "Diabetes": {
        "data": "data/diabetes_processed.csv",
        "target": ["class"],
        "model_dir": "models/diabetes"
    }
}

# 4. Available machine learning models
model_files = {
    "Logistic Regression": "logistic_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "SVM": "svm.pkl",
    "XGBoost": "xgboost.pkl"
}

# 5. Select disease
st.subheader("Select Disease")

selected_disease = st.selectbox(
    "Choose a disease",
    list(diseases.keys())
)

# 6. Load expected feature columns
@st.cache_data
def get_feature_columns(disease):

    config = diseases[disease]

    df = pd.read_csv(config["data"])

    X = df.drop(columns=config["target"])

    return list(X.columns)


try:

    feature_columns = get_feature_columns(selected_disease)

    st.success(
        f"{selected_disease}: "
        f"{len(feature_columns)} input features required."
    )

except Exception as e:

    st.error(f"Dataset loading error: {e}")
    st.stop()

# 7. Select machine learning algorithm
st.subheader("Select Machine Learning Model")

selected_model = st.selectbox(
    "Choose an algorithm",
    list(model_files.keys())
)

# 8. Upload CSV file
st.subheader("Upload Patient Data")

st.write(
    "Upload a CSV file containing the required input "
    "features. Do not include the target column."
)

uploaded_file = st.file_uploader(
    "Upload CSV file",
    type=["csv"]
)

# 9. Make predictions
if uploaded_file is not None:

    try:

        df = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Dataset")

        st.dataframe(df.head())

        # Check for duplicate column names
        if df.columns.duplicated().any():
            st.error("CSV contains duplicate column names.")
            st.stop()

        # Check missing features
        missing_columns = [
            col for col in feature_columns
            if col not in df.columns
        ]

        if missing_columns:

            st.error(
                f"Missing required features: {missing_columns}"
            )
            st.stop()

        # Arrange columns in the correct training order
        X = df[feature_columns].copy()

        # Convert input features to numeric values
        X = X.apply(pd.to_numeric, errors="coerce")

        # Check missing or invalid values
        if X.isnull().any().any():

            invalid_columns = X.columns[
                X.isnull().any()
            ].tolist()

            st.error(
                f"Missing or invalid values found in: "
                f"{invalid_columns}"
            )
            st.stop()

        # Prediction button
        if st.button("Predict", type="primary"):

            # Load selected model
            model_path = (
                Path(diseases[selected_disease]["model_dir"])
                / model_files[selected_model]
            )

            if not model_path.exists():

                st.error(f"Model file not found: {model_path}")
                st.stop()

            model = joblib.load(model_path)

            # Generate predictions
            predictions = model.predict(X)

            # Store results
            results = df.copy()

            results["Predicted Class"] = predictions

            # Display predictions
            st.subheader("Prediction Results")

            st.dataframe(results)

            st.success(
                f"{selected_disease} prediction completed "
                f"using {selected_model}!"
            )

            # Download results
            csv_data = results.to_csv(index=False)

            st.download_button(
                label="Download Prediction Results",
                data=csv_data,
                file_name="disease_prediction_results.csv",
                mime="text/csv"
            )

    except Exception as e:

        st.error(f"An error occurred: {e}")

# 10. Footer
st.divider()

st.caption(
    "Disease Prediction System | Machine Learning Internship Project"
)
