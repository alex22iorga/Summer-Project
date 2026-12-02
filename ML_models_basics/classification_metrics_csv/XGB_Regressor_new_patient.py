import pandas as pd
import numpy as np
import itertools
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost
from xgboost import XGBRegressor
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import ShuffleSplit
from pathlib import Path


import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_ML_data import data_cleaned

data_cleaned = data_cleaned.copy()


# Keep just patients that were at least 5 years in the study
data_cleaned = data_cleaned[data_cleaned["Year of diagnosis"] < 2018]

# Number of data points
print(f"Number of data points: {len(data_cleaned)}")

# Select the prediction target
def get_groups_survival_months(row):
    return (row["Survival months"] // 12) + 1


data_cleaned["Survival months grouped"] = data_cleaned.apply(
    get_groups_survival_months, axis=1
)
data_cleaned = data_cleaned.drop(columns=["Survival months"])
y = data_cleaned["Survival months grouped"]


# Choosing features
X = data_cleaned.drop(columns=["Survival months grouped"])


# Divide data into training and validation subsets
X_train_full, X_valid_full, y_train, y_valid = train_test_split(
    X, y, train_size=0.8, test_size=0.2, random_state=0
)

# Select categorical columns
categorical_cols = [
    cname for cname in X_train_full.columns if X_train_full[cname].dtype == "object"
]

# Select numerical columns
numerical_cols = [
    cname
    for cname in X_train_full.columns
    if X_train_full[cname].dtype in ["int64", "float64"]
]


# Keep selected columns only
my_cols = categorical_cols + numerical_cols
X_train = X_train_full[my_cols].copy()
X_valid = X_valid_full[my_cols].copy()


# Select year of diagnosis column - we will add it to X for keplan meier
year_of_diagnosis_valid = X_valid["Year of diagnosis"]
year_of_diagnosis_train = X_train["Year of diagnosis"]


# Drop the column from everywhere
X_train = X_train.drop(columns=["Year of diagnosis"])
X_valid = X_valid.drop(columns=["Year of diagnosis"])
numerical_cols = [col for col in numerical_cols if col != "Year of diagnosis"]


# Preprocessing for numerical data
numerical_transformer = SimpleImputer(strategy="constant")


# Preprocessing for categorical data
categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)


# Bundle preprocessing for numerical and categorical data
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_cols),
        ("cat", categorical_transformer, categorical_cols),
    ]
)


# Bundle preprocessing and modeling code in a pipeline
my_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", XGBRegressor(n_jobs=-1, random_state=0)),
    ]
)


# Creating the grid
param_grid = {
    "model__n_estimators": [100, 300, 500],
    "model__learning_rate": [0.05, 0.1, 0.5, 0.8],
}

# Grid search
grid_search = GridSearchCV(
    estimator=my_pipeline,
    param_grid=param_grid,
    cv=5,  # 5-fold cross-validation
    scoring="neg_mean_absolute_error",
    n_jobs=-1,  # parallel processing
)

grid_search.fit(X_train, y_train)

print("Best parameters:", grid_search.best_params_)

# Use the best model
model = grid_search.best_estimator_

# Preprocessing of validation data, get predictions
preds = model.predict(X_valid)


# Example: new patient -- treatment scenario comparison
# 65yo, 2cm (20mm), grade 3, 1 positive node, 3 nodes examined,
# ER+/PR+, year 2010
new_patient_template = X_train.iloc[[0]].copy()   # real row -> every expected column present

known_fields = {
    "Age approximation": 65,
    "Year of diagnosis grouped": 9.0,   # (2010 - 1992) // 2
    "SIZE(CM)": 2,
    "GRADE": 3,
    "Regional nodes positive (1988+)": 1,
    "Regional nodes examined (1988+)": 3,
    "ER Status Recode Breast Cancer (1990+) binary": 1,
    "PR Status Recode Breast Cancer (1990+) binary": 1,
}
for col, val in known_fields.items():
    if col in new_patient_template.columns:
        new_patient_template[col] = val
    else:
        print(f"WARNING: '{col}' not in X_train -- check the exact column name")

# Binary treatment columns to vary
binary_cols = [
    "Radiation Binary",
    "Surgery Binary",
    "Chemotherapy Binary",
]

# sanity check the column names exist
for col in binary_cols:
    if col not in new_patient_template.columns:
        print(f"WARNING: '{col}' not in X_train -- check the exact column name")

ml_reg_results = {}
for combo in itertools.product([0, 1], repeat=len(binary_cols)):
    row = new_patient_template.copy()
    for col, val in zip(binary_cols, combo):
        if col in row.columns:
            row[col] = val
    label = "".join(str(b) for b in combo)
    pred = model.predict(row)[0]
    ml_reg_results[label] = pred
    combo_desc = ", ".join(f"{col}={val}" for col, val in zip(binary_cols, combo))
    print(f"{label} ({combo_desc}): predicted bucket = {pred:.4f}")

# Benefit of each scenario relative to baseline (all 0s = no treatment)
baseline_label = "0" * len(binary_cols)
print(f"\nBenefit relative to baseline ({baseline_label} = no treatment):")
for label, pred in ml_reg_results.items():
    if label != baseline_label:
        diff = pred - ml_reg_results[baseline_label]
        print(f"  {label}: {diff:+.4f} bucket(s)")