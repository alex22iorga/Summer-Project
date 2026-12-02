from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


# Starting from this file, go up one level to ML_models_basics
base_folder = Path(__file__).resolve().parents[1]

# Build the path into csv_documents
csv_path = base_folder / "csv_documents" / "survival_regression_XGBoost.csv"

# Read the CSV
df = pd.read_csv(csv_path)

# Pull out the Series
y_valid = df["y_valid"]
preds = df["preds"]


# Calculate +- 2 years error
specific_number = 6

# First lets fix y_valid
df_specific = df[df["y_valid"] == specific_number]
df_specific_error = df_specific[
    (
        (df_specific["preds"] <= df_specific["y_valid"] + 2)
        & (df_specific["preds"] >= df_specific["y_valid"] - 2)
    )
]
error = df_specific_error.shape[0] / df_specific.shape[0]
print(
    "Probability that for y_valid =", specific_number, "we predict +- 2 years:", error
)

# Plotting the distribution
df_specific_plot = df_specific["preds"].value_counts().sort_index()
plt.figure(figsize=(12, 6))
df_specific_plot.plot(kind="bar")
plt.xlabel("Predicted survived years")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.title(
    f"Distribution of the predicted survived years when the actual value is {specific_number}"
)
plt.show()


# We can now fix preds
# This idea doesn't work here because we are doing regression
# Regression algorithms don't output integer values
df_specific_new = df[df["preds"] == specific_number]
df_specific_error_new = df_specific_new[
    (
        (df_specific_new["y_valid"] <= df_specific_new["preds"] + 2)
        & (df_specific_new["y_valid"] >= df_specific_new["preds"] - 2)
    )
]
error_new = df_specific_error_new.shape[0] / df_specific_new.shape[0]
print(
    "Probability that for predicting =",
    specific_number,
    "the real number was +- 2 years:",
    error_new,
)

# Plotting the distribution
df_specific_new_plot = df_specific_new["y_valid"].value_counts().sort_index()
plt.figure(figsize=(12, 6))
df_specific_new_plot.plot(kind="bar")
plt.xlabel("Actual survived years")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.title(
    f"Distribution of the actual survived years when we predicted {specific_number}"
)
plt.show()
