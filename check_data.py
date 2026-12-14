import pandas as pd

df = pd.read_csv("data/breast_cancer_data.csv")

print(df.groupby("diagnosis")["diagnosis_name"].unique())