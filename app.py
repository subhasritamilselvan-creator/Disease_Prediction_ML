
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🩺",
    layout="wide"
)

st.title("Breast Cancer Prediction System")
st.write("Machine Learning Based Disease Prediction")

st.info(
    "This application is an educational demonstration "
    "and is not a substitute for medical diagnosis."
)

# Model selection
model_files = {
    "Logistic Regression": "logistic_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "SVM": "svm.pkl",
    "XGBoost": "xgboost.pkl"
}

selected_model = st.selectbox(
    "Select Machine Learning Model",
    list(model_files.keys())
)

# Upload dataset
uploaded_file = st.file_uploader(
    "Upload CSV file containing the 30 input features",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Dataset")
    st.dataframe(df.head())

    if st.button("Predict"):

        try:
            model_path = Path("models") / model_files[selected_model]
            model = joblib.load(model_path)

            predictions = model.predict(df)

            results = df.copy()
            results["Predicted Diagnosis"] = predictions

            st.subheader("Prediction Results")
            st.dataframe(results)

            st.success("Prediction completed successfully!")

            st.download_button(
                "Download Predictions",
                results.to_csv(index=False),
                "prediction_results.csv",
                "text/csv"
            )

        except Exception as e:
            st.error(f"Error: {e}")
