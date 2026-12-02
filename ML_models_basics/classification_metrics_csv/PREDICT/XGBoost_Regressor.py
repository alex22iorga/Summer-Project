import pandas as pd
import numpy as np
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

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from V11_ML_data import data_cleaned

data_cleaned = data_cleaned.copy()


# Filter the dataset
data_cleaned = (
    data_cleaned[data_cleaned["Year of diagnosis"] < 2018]  # keep patients with >=5 years in study
    .drop(columns=["Regional nodes examined (1988+)", "Chemotherapy Binary"])  # not used in PREDICT model
    .loc[lambda df: df["Surgery Binary"] == 1]  # PREDICT model only applies to surgery patients
)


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


# Training stays on everything; only the comparison gets windowed
eval_mask = year_of_diagnosis_valid >= 2008

# Window the validation data to only include patients diagnosed in 2008 or later
y_valid_windowed = y_valid[eval_mask]

# Window the predictions to only include patients diagnosed in 2008 or later
preds_windowed = preds[eval_mask]


# Evaluate the model with MAE
MAE_score = mean_absolute_error(y_valid_windowed, preds_windowed)
print("MAE:", MAE_score)


# Evaluate the model with MSE
MSE_score = mean_squared_error(y_valid_windowed, preds_windowed)
print("MSE:", MSE_score)


# Evaluate the model with RMSE
RMSE_score = np.sqrt(MSE_score)
print("RMSE:", RMSE_score)


# Evaluate the model with r^2 score
R2_score = r2_score(y_valid_windowed, preds_windowed)
print("R2:", R2_score)