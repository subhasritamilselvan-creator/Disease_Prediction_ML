# Disease Prediction Using Machine Learning

## 1. Project Overview

The **Disease Prediction Using Machine Learning** project is a machine-learning-based application designed to predict three types of diseases:

- Breast Cancer
- Heart Disease
- Diabetes

The project uses different machine learning algorithms to analyze medical datasets and generate predictions based on the input features.

A user-friendly web application is developed using **Streamlit**, allowing users to upload CSV files, select a disease, choose a machine learning model, and view prediction results.

**Note:** This project is developed for educational purposes only. It is not intended to replace professional medical diagnosis or advice.

## 2. Objectives

- To understand and implement machine learning algorithms.
- To preprocess and analyze medical datasets.
- To train and evaluate different machine learning models.
- To compare the performance of multiple algorithms.
- To develop an interactive disease prediction application using Streamlit.

## 3. Diseases Covered

### Breast Cancer Prediction
Uses medical features to predict the breast cancer class.

### Heart Disease Prediction
Uses patient-related health features to predict the heart disease class.

### Diabetes Prediction
Uses health-related features and symptoms to predict the diabetes class.

## 4. Machine Learning Algorithms Used

Four machine learning algorithms are implemented for each disease:

1. **Logistic Regression:** A classification algorithm used to predict one of two classes.
2. **Random Forest:** An ensemble learning algorithm that combines multiple decision trees.
3. **Support Vector Machine (SVM):** A classification algorithm that identifies a decision boundary between classes.
4. **XGBoost:** An optimized gradient boosting algorithm used for classification.

## 5. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Joblib
- Streamlit
- VS Code
- Git and GitHub

## 6. Project Structure

```text
Disease_Prediction_ML/
│
├── data/
│   ├── breast_cancer_data.csv
│   ├── heart_disease_data.csv
│   ├── diabetes_processed.csv
│   └── test_input.csv
│
├── models/
│   ├── breast_cancer/
│   ├── heart_disease/
│   └── diabetes/
│
├── results/
│   ├── Model evaluation CSV files
│   └── Confusion matrix images
│
├── app.py
├── create_test_csv.py
├── train_diabetes_models.py
├── train_heart_models.py
├── evaluate_models.py
├── evaluate_heart_models.py
├── evaluate_diabetes_models.py
├── requirements.txt
└── README.md
```

*Note: The structure above describes the main project files. Keep the actual folder and file names consistent with your GitHub repository.*

## 7. Project Workflow

1. **Data Collection:** Medical datasets are loaded using Pandas.
2. **Data Preprocessing:** Features and target columns are separated.
3. **Data Splitting:** The datasets are divided into training and testing sets using an 80:20 ratio.
4. **Model Training:** Four machine learning algorithms are trained for each disease.
5. **Model Evaluation:** Models are evaluated using accuracy, precision, recall, and F1-score.
6. **Model Saving:** Trained models are saved as `.pkl` files using Joblib.
7. **Application Development:** A Streamlit application is developed to provide predictions.
8. **Testing:** All three disease prediction modules are tested using CSV input files.

## 8. Model Evaluation

The following evaluation metrics are used:

- **Accuracy:** Measures the overall percentage of correct predictions.
- **Precision:** Measures how many positive predictions are correct.
- **Recall:** Measures how many actual positive cases are identified.
- **F1-Score:** Combines precision and recall into a single metric.
- **Confusion Matrix:** Shows the correct and incorrect classifications.

The evaluation results are saved as CSV files, and confusion matrix graphs are generated for model comparison.

## 9. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the Project Folder

```bash
cd Disease_Prediction_ML
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your web browser.

## 10. How to Use the Application

1. Open the Streamlit application.
2. Select one of the three diseases.
3. Choose a machine learning algorithm.
4. Upload a CSV file containing the required input features.
5. Click the **Predict** button.
6. View the prediction results.
7. Download the prediction results if required.

## 11. Project Outcome

The project successfully implements a multi-disease prediction application using four machine learning algorithms.

The application provides an interactive interface for selecting diseases, choosing models, uploading datasets, and viewing prediction results.

All three disease modules were tested successfully in the Streamlit application.

## 12. Future Enhancements

- Improve model performance using additional datasets.
- Add more disease prediction modules.
- Develop a more advanced user interface.
- Improve model interpretability.
- Deploy the application online.

## 13. Conclusion

This project provided practical experience in Python programming, data preprocessing, machine learning model development, model evaluation, and web application development.

It demonstrates how machine learning algorithms can be applied to medical datasets for educational disease classification tasks.

---

**Developed using Python and Machine Learning.**