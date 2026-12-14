# Disease Prediction from Medical Data Using Machine Learning

## 1. Project Overview

This project develops a machine learning-based disease prediction system using medical data. It uses the Breast Cancer Wisconsin dataset to classify tumors as Benign or Malignant based on medical measurements.

The project implements multiple machine learning algorithms and compares their performance to identify how effectively they classify the dataset.

## 2. Project Objectives

- Analyze medical data using Python.
- Perform data preprocessing and cleaning.
- Conduct Exploratory Data Analysis (EDA).
- Visualize important patterns and relationships in the dataset.
- Train multiple machine learning classification models.
- Evaluate and compare model performance.
- Develop an interactive prediction application using Streamlit.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Streamlit

## 4. Dataset Description

The project uses the Breast Cancer Wisconsin dataset.

The dataset contains medical measurements of cell nuclei. These measurements are used as input features for predicting the diagnosis category.

The target variable is:

- **Benign (B):** Non-cancerous tumor.
- **Malignant (M):** Cancerous tumor.

## 5. Data Preprocessing

The following preprocessing activities are performed:

- Loading the dataset using Pandas.
- Checking missing values.
- Removing unnecessary columns where appropriate.
- Separating input features and target variables.
- Splitting the dataset into training and testing sets.

## 6. Exploratory Data Analysis (EDA)

Exploratory Data Analysis is performed to understand the dataset and identify patterns.

Visualizations include:

- Disease distribution chart.
- Diagnosis pie chart.
- Correlation heatmap.
- Mean area distribution.
- Mean perimeter distribution.

## 7. Machine Learning Algorithms

Four classification algorithms are implemented:

1. Logistic Regression
2. Random Forest
3. Support Vector Machine (SVM)
4. XGBoost

The trained models are saved as Pickle files in the `models/` directory.

## 8. Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

### Model Performance

| Algorithm | Accuracy |
|---|---:|
| Logistic Regression | 98.25% |
| Random Forest | 95.61% |
| SVM | 98.25% |
| XGBoost | 94.74% |

These values represent the evaluation results obtained in this project and are not evidence of clinical diagnostic performance.

## 9. Application Development

An interactive web application is developed using Streamlit.

Application features:

- Select a machine learning model.
- Upload medical input data in CSV format.
- Preview uploaded data.
- Generate disease category predictions.
- Download prediction results.

## 10. Project Structure

```text
Disease_Prediction_ML/
│
├── data/
├── graphs/
├── models/
├── results/
│
├── app.py
├── check_data.py
├── create_test_csv.py
├── data_preprocessing.py
├── eda.py
├── evaluate_models.py
├── train_models.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 11. Installation and Execution

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the project directory

```bash
cd Disease_Prediction_ML
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

### Step 4: Activate the environment (Windows)

```bash
.venv\Scripts\activate
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the application

```bash
python -m streamlit run app.py
```

## 12. Results

The project successfully trains and evaluates four machine learning classification models.

The evaluation results and confusion matrices are saved in the `results/` directory. Exploratory data analysis graphs are saved in the `graphs/` directory.

## 13. Conclusion

This project demonstrates the application of machine learning techniques in medical data classification. It includes data preprocessing, visualization, model training, model evaluation, and an interactive Streamlit application.

The system is intended for educational and research purposes only. It is not a clinically validated diagnostic tool and must not be used to make medical decisions.