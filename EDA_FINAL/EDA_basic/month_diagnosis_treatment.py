import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()

# Extracting the 'Year of diagnosis' column
months = data_cleaned["Months from diagnosis to treatment"].value_counts()

# Plotting the distribution
plt.figure(figsize=(12, 6))
months.plot(kind="bar")
plt.xlabel("Number of months from diagnosis to treatment")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.title("Distribution of the number of months from diagnosis to treatment")
plt.show()


# Code for NPI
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


# Create a new column with the NPI score.
def get_npi_score(row):
    return round(
        row["Overall Grade"] + row["Lymph Node Score"] + 0.02 * row["Tumor_Size"], 2
    )


data_cleaned["NPI"] = data_cleaned.apply(get_npi_score, axis=1)


# Creata a new column with the prognostic groups
def get_prognostic_NPI(row):
    NPI_score = row["NPI"]
    if NPI_score <= 2.4:
        return "Excellent"
    elif 2.4 < NPI_score <= 3.4:
        return "Good"
    elif 3.4 < NPI_score <= 5.4:
        return "Moderate"
    else:
        return "Poor"


data_cleaned = data_cleaned.copy()
data_cleaned["Prognostic NPI"] = data_cleaned.apply(get_prognostic_NPI, axis=1)


# Select relevant rows
data_cleaned1 = data_cleaned[(data_cleaned["Months from diagnosis to treatment"] == 1)]

data_cleaned2 = data_cleaned[(data_cleaned["Months from diagnosis to treatment"] == 0)]


data_cleaned3 = data_cleaned[(data_cleaned["Months from diagnosis to treatment"] == 2)]


data_cleaned4 = data_cleaned[
    (
        (data_cleaned["Months from diagnosis to treatment"] != 0)
        & (data_cleaned["Months from diagnosis to treatment"] != 1)
        & (data_cleaned["Months from diagnosis to treatment"] != 2)
    )
]

prognostic1 = data_cleaned1["Prognostic NPI"]
prognostic2 = data_cleaned2["Prognostic NPI"]
prognostic3 = data_cleaned3["Prognostic NPI"]
prognostic4 = data_cleaned4["Prognostic NPI"]


colors = ["red", "green", "blue", "green"]
grade_order = ["Moderate", "Good", "Excellent", "Poor"]

# Get counts reindexed in the fixed order
prognostic1 = prognostic1.value_counts().reindex(grade_order, fill_value=0)
prognostic2 = prognostic2.value_counts().reindex(grade_order, fill_value=0)
prognostic3 = prognostic3.value_counts().reindex(grade_order, fill_value=0)
prognostic4 = prognostic4.value_counts().reindex(grade_order, fill_value=0)


# Plotting the distribution of prognostic NPI
plt.figure()
plt.pie(prognostic1, labels=prognostic1.index, colors=colors)
plt.title("Distribution of the Prognostic NPI for patients who waited about a month")
plt.show()

plt.figure()
plt.pie(prognostic2, labels=prognostic2.index, colors=colors)
plt.title(
    "Distribution of the Prognostic NPI for patients who waited less than a month"
)
plt.show()

plt.figure()
plt.pie(prognostic3, labels=prognostic3.index, colors=colors)
plt.title("Distribution of the Prognostic NPI for patients who waited about two months")
plt.show()

plt.figure()
plt.pie(prognostic4, labels=prognostic4.index, colors=colors)
plt.title(
    "Distribution of the Prognostic NPI for patients who waited more than 2 months or not recorded"
)
plt.show()
