import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
import xgboost
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import ShuffleSplit
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import roc_auc_score
from sklearn.metrics import matthews_corrcoef
import seaborn as sns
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
    return row["Survival months"] // 12


data_cleaned["Survival months grouped"] = data_cleaned.apply(
    get_groups_survival_months, axis=1
)

data_cleaned = data_cleaned.drop(columns=["Survival months"])
y0 = data_cleaned["Survival months grouped"]


# Choosing features
X = data_cleaned.drop(columns=["Survival months grouped"])


# Divide data into training and validation subsets
X_train_full, X_valid_full, y_train0, y_valid0 = train_test_split(
    X, y0, train_size=0.8, test_size=0.2, random_state=0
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
        ("model", XGBClassifier(n_jobs=-1, random_state=0)),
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
    scoring="accuracy",
    n_jobs=-1,  # parallel processing
)

grid_search.fit(X_train, y_train0)

print("Best parameters:", grid_search.best_params_)

# Use the best model
model = grid_search.best_estimator_

# Preprocessing of validation data, get predictions
preds0 = model.predict(X_valid)

# Convert target to the same scale
y_train = y_train0 + 1
y_valid = y_valid0 + 1
y = y0 + 1
# Convert predictions to the same scale
preds = preds0 + 1


# Training stays on everything; only the comparison gets windowed
eval_mask = year_of_diagnosis_valid >= 2008

# Window the validation data to only include patients diagnosed in 2008 or later
y_valid_windowed = y_valid[eval_mask]

# Window the predictions to only include patients diagnosed in 2008 or later
preds_windowed = preds[eval_mask]


# Create the 2x2 Matrix - Create bins for TN, TP, FN, and FP
# We will classify as 1 (positive) if survived less than or equal
# to 8 years, else 0 (negative)

# Bin at <= 8
y_valid_bin = (y_valid_windowed <= 8).astype(int)
preds_bin   = (preds_windowed <= 8).astype(int)
cm_bin = confusion_matrix(y_valid_bin, preds_bin, labels=[0, 1])


# Define TN, TP, FN, and FP
# cm prints the following matrix:
# [[TN, FP],
# [FN, TP]]

TN = cm_bin[0, 0]  # y_valid > 8, preds > 8
FP = cm_bin[0, 1]  # y_valid > 8, preds <= 8
FN = cm_bin[1, 0]  # y_valid <= 8, preds > 8
TP = cm_bin[1, 1]  # y_valid <= 8, preds <= 8


# 1) Evaluate the model with accuracy score
accuracy_bin = accuracy_score(y_valid_bin, preds_bin)
print("Accuracy:", accuracy_bin)

# 2) Evaluate the model with classification accuracy
classification_accuracy = (TP + TN) / float(
    TP + TN + FP + FN
)
print("Classification accuracy : {0:0.4f}".format(classification_accuracy))

# 3) Evaluate the model with classification error
classification_error = (FP + FN) / float(TP + TN + FP + FN)
print("Classification error : {0:0.4f}".format(classification_error))

# 4) Evaluate the model with precision score
precision = TP / float(TP + FP)
print("Precision : {0:0.4f}".format(precision))

# 5) Evaluate the model with recall
recall = TP / float(TP + FN)
print("Recall or Sensitivity : {0:0.4f}".format(recall))

# 6) Evaluate the model with true positive rate
true_positive_rate = TP / float(TP + FN)
print("True Positive Rate : {0:0.4f}".format(true_positive_rate))

# 7) Evaluate the model with false positive rate
false_positive_rate = FP / float(FP + TN)
print("False Positive Rate : {0:0.4f}".format(false_positive_rate))

# 8) Evaluate the model with specificity
specificity = TN / (TN + FP)
print("Specificity : {0:0.4f}".format(specificity))

#  9) Evaluate the model with F1 score
F1_score = 2 * TP / (2 * TP + FP + FN)
print("F1_score: {0:0.4f}".format(F1_score))

# 10) Evaluate the model with ROC-AUC score
ROC_AUC = roc_auc_score(y_valid_bin, preds_bin)
print("ROC AUC : {:.4f}".format(ROC_AUC))

# 11) Evaluate the model with MCC score
mcc = matthews_corrcoef(y_valid_bin, preds_bin)
print("MCC score:", mcc)