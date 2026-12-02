import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
import scipy.stats as sps
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import ShuffleSplit
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
from lifelines import KaplanMeierFitter
from pathlib import Path


import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_ML_data import data_cleaned

data_cleaned = data_cleaned.copy()


# Keep just patients that were at least 5 years in the study
data_cleaned = data_cleaned[data_cleaned["Year of diagnosis"] < 2018]


# Keep just patients that were at least 5 years in the study
data_cleaned = data_cleaned[data_cleaned["Year of diagnosis"] < 2018]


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
numerical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="constant")),
        ("scaler", StandardScaler()),
    ]
)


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
        (
            "model",
            MLPClassifier(
                hidden_layer_sizes=(10, 5),
                solver="adam",
                tol=1e-6,
                activation="relu",
                random_state=0,
            ),
        ),
    ]
)


# Creating the grid
param_grid = {
    "model__alpha": 10.0 ** -np.arange(1, 7),
    "model__learning_rate_init": [0.001, 0.01, 0.1],
}


# Grid search
grid_search = GridSearchCV(
    estimator=my_pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,  # parallel processing
)

grid_search.fit(X_train, y_train)

print("Best parameters:", grid_search.best_params_)

# Use the best model
model = grid_search.best_estimator_

# Preprocessing of validation data, get predictions
preds = model.predict(X_valid)

# Evaluate the model with accuracy score
accuracy_valid = accuracy_score(y_valid, preds)
print("accuracy:", accuracy_valid)

# Evaluate null accuracy
null_accuracy = y_train.value_counts(normalize=True).iloc[0]
print("Null Accuracy:", null_accuracy)


# Save the y_valid and preds in the csv
# 1) Point at ML_models_basics/csv_documents
base_folder = Path(__file__).resolve().parents[1]
csv_folder = base_folder / "csv_documents"
csv_folder.mkdir(exist_ok=True)

# 2) Build your results DataFrame
df_results = pd.DataFrame({"y_valid": y_valid, "preds": preds})

# 3) Save with distinct names
csv_path = csv_folder / "survival_classification_MLP.csv"
df_results.to_csv(csv_path, index=False)


# Evaluare confusion matrix
cm = confusion_matrix(y_valid, preds)
# labels = sorted(y.unique())  # get class labels
labels = model.named_steps["model"].classes_

# Plot the confusion matrix
plt.figure(figsize=(18, 18))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.yticks(rotation=0)
plt.title("Confusion Matrix")
plt.show()


# Evaluate the model with Cross-validation
# We create shuffled splits to get constant different results
cv_shuffle = ShuffleSplit(n_splits=15, test_size=0.2)  # 20% validation fold each split
CROSS_VALID_scores = cross_val_score(
    model, X, y, cv=cv_shuffle, scoring="accuracy", n_jobs=-1
)
print("Accuracy scores for each CV split:", CROSS_VALID_scores)
print("Mean accuracy score using Cross-validation:", CROSS_VALID_scores.mean())


# Check for underfitting and overfitting
# Predict on training set
train_preds = model.predict(X_train)
accuracy_train = accuracy_score(y_train, train_preds)
print(
    "Check for under/overfitting: (accuracy_validation) / (accuracy_training) = ",
    accuracy_valid / accuracy_train,
)

# Survival Analysis
kmf_actual = KaplanMeierFitter()
kmf_pred = KaplanMeierFitter()

# Add year of diagnosis
X_valid["Year of diagnosis"] = year_of_diagnosis_valid

# Analysis windows: (max diagnosis year, survival horizon)
time_horizons = {
    "5-year Survival": (2017, 5),
    "10-year Survival": (2012, 10),
    "15-year Survival": (2007, 15),
}

for title, (max_year, horizon) in time_horizons.items():
    # Mask for validation subset only
    mask = X_valid["Year of diagnosis"] <= max_year

    # Filter y_valid and preds accordingly
    y_actual_sub = y_valid[mask].copy()
    y_pred_sub = preds[mask].copy()

    # Create durations in years (cap at horizon)
    durations_actual = np.minimum(y_actual_sub, horizon)
    durations_pred = np.minimum(y_pred_sub, horizon)

    # CENSORING: Event observed only if death occurred before horizon
    event_actual = (y_actual_sub < horizon).astype(int)
    event_pred = (y_pred_sub < horizon).astype(int)

    # Fit KM curves
    kmf_actual.fit(
        durations=durations_actual, event_observed=event_actual, label="Actual"
    )
    kmf_pred.fit(durations=durations_pred, event_observed=event_pred, label="Predicted")

    # Plot
    plt.figure(figsize=(7, 5))
    kmf_actual.plot_survival_function(ci_show=False, color="blue")
    kmf_pred.plot_survival_function(ci_show=False, color="orange")
    plt.axvline(horizon, color="red", linestyle="--", alpha=0.7)
    plt.xlim(0, horizon)
    plt.ylim(0, 1)
    plt.xlabel("Years since diagnosis")
    plt.ylabel("Survival probability")
    plt.title(f"Kaplan–Meier {title} (Diagnosis ≤ {max_year})")
    plt.legend()
    plt.show()
