import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()


# Change tumour size column
def get_groups_tumour_size(row):
    size = row["SIZE(CM)"]
    lower = (size // 0.5) * 0.5
    upper = lower + 0.4
    return f"{lower:.1f} - {upper:.1f}"


data_cleaned["Tumour size grouped"] = data_cleaned.apply(get_groups_tumour_size, axis=1)


# Get all unique bins sorted numerically
bin_labels = sorted(
    data_cleaned["Tumour size grouped"].unique(), key=lambda x: float(x.split(" - ")[0])
)

# Convert to ordered categorical
data_cleaned["Tumour size grouped"] = pd.Categorical(
    data_cleaned["Tumour size grouped"], categories=bin_labels, ordered=True
)


# Create a new column with the limph node score.
def get_limph_score(row):
    number = row["Regional nodes positive (1988+)"]
    if number == 0:
        return 1
    elif 1 <= number <= 3:
        return 2
    elif number > 3:
        return 3


data_cleaned["Lymph Node Score"] = data_cleaned.apply(get_limph_score, axis=1)


# Create a contingency table
heatmap_data = pd.crosstab(
    data_cleaned["Tumour size grouped"], data_cleaned["Lymph Node Score"]
)


plt.figure(figsize=(8, 6))
alex = sns.heatmap(
    heatmap_data,
    annot=True,
    fmt="d",
    cmap="Blues",
    annot_kws={"fontsize": 12},
    cbar_kws={"label": "Number of Patients"},
)

# Access the colorbar
cbar = alex.collections[0].colorbar

# Change font of the colorbar label
cbar.set_label("Number of Patients", fontsize=14)

# Plot labels
plt.xlabel("Lymph Node Score", fontsize=18)
plt.ylabel("Tumour Size Group (5 mm bins)", fontsize=18)
plt.xticks(fontsize=12)
plt.yticks(rotation=0, fontsize=12)
plt.tight_layout()
plt.show()


# Normalise the heatmap
# Column‑wise normalize to [0,1]
heatmap_norm = heatmap_data.div(heatmap_data.max(axis=0), axis=1)


# Plot the normalized values, but annotate with the original counts
plt.figure(figsize=(8, 6))
sns.heatmap(
    heatmap_norm,
    annot=heatmap_data,  # show raw counts
    fmt="d",
    cmap="Blues",  # or any single gradient you like
    cbar=False,
)


plt.xlabel("Lymph Node Score", fontsize=20)
plt.ylabel("Tumour Size Group (5 mm bins)", fontsize=20)
plt.yticks(rotation=0)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.tight_layout()
plt.show()
