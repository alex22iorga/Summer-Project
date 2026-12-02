import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()

# Check if there are any problems in the 2 columns showing death cause

print(
    data_cleaned[
        (
            data_cleaned["SEER cause-specific death classification"]
            == "Alive or dead of other cause"
        )
        & (
            data_cleaned["SEER other cause of death classification"]
            == "Alive or dead due to cancer"
        )
    ].shape[0]
)

print(
    data_cleaned[
        (
            data_cleaned["SEER cause-specific death classification"]
            == "Alive or dead of other cause"
        )
        & (
            data_cleaned["SEER other cause of death classification"]
            == "Dead (attributable to causes other than this cancer dx)"
        )
    ].shape[0]
)

print(
    data_cleaned[
        (
            data_cleaned["SEER cause-specific death classification"]
            == "Alive or dead of other cause"
        )
        & (
            data_cleaned["SEER other cause of death classification"]
            == "Dead (missing/unknown COD)"
        )
    ].shape[0]
)

print(
    data_cleaned[
        (
            data_cleaned["SEER cause-specific death classification"]
            == "Dead (attributable to this cancer dx)"
        )
        & (
            data_cleaned["SEER other cause of death classification"]
            == "Alive or dead due to cancer"
        )
    ].shape[0]
)


print(
    data_cleaned[
        (
            data_cleaned["SEER cause-specific death classification"]
            == "Dead (attributable to this cancer dx)"
        )
        & (
            data_cleaned["SEER other cause of death classification"]
            == "Dead (attributable to causes other than this cancer dx)"
        )
    ].shape[0]
)


print(
    data_cleaned[
        (
            data_cleaned["SEER cause-specific death classification"]
            == "Dead (attributable to this cancer dx)"
        )
        & (
            data_cleaned["SEER other cause of death classification"]
            == "Dead (missing/unknown COD)"
        )
    ].shape[0]
)


print(
    data_cleaned[
        (
            data_cleaned["SEER cause-specific death classification"]
            == "Dead (missing/unknown COD)"
        )
        & (
            data_cleaned["SEER other cause of death classification"]
            == "Alive or dead due to cancer"
        )
    ].shape[0]
)


print(
    data_cleaned[
        (
            data_cleaned["SEER cause-specific death classification"]
            == "Dead (missing/unknown COD)"
        )
        & (
            data_cleaned["SEER other cause of death classification"]
            == "Dead (attributable to causes other than this cancer dx)"
        )
    ].shape[0]
)

print(
    data_cleaned[
        (
            data_cleaned["SEER cause-specific death classification"]
            == "Dead (missing/unknown COD)"
        )
        & (
            data_cleaned["SEER other cause of death classification"]
            == "Dead (missing/unknown COD)"
        )
    ].shape[0]
)

print(
    data_cleaned[
        (data_cleaned["Year of death recode"] == "Alive at last contact")
    ].shape[0]
)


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
data_cleaned1 = data_cleaned[
    (
        (
            data_cleaned["SEER cause-specific death classification"]
            == "Alive or dead of other cause"
        )
        & (
            data_cleaned["SEER other cause of death classification"]
            == "Alive or dead due to cancer"
        )
    )
]

data_cleaned2 = data_cleaned[
    (
        (
            data_cleaned["SEER cause-specific death classification"]
            == "Alive or dead of other cause"
        )
        & (
            data_cleaned["SEER other cause of death classification"]
            == "Dead (attributable to causes other than this cancer dx)"
        )
    )
]

data_cleaned3 = data_cleaned[
    (
        (
            data_cleaned["SEER cause-specific death classification"]
            == "Dead (attributable to this cancer dx)"
        )
        & (
            data_cleaned["SEER other cause of death classification"]
            == "Alive or dead due to cancer"
        )
    )
]

data_cleaned4 = data_cleaned[
    (
        (
            data_cleaned["SEER cause-specific death classification"]
            == "Dead (missing/unknown COD)"
        )
        & (
            data_cleaned["SEER other cause of death classification"]
            == "Dead (missing/unknown COD)"
        )
    )
]

prognostic1 = data_cleaned1["Prognostic NPI"]
prognostic2 = data_cleaned2["Prognostic NPI"]
prognostic3 = data_cleaned3["Prognostic NPI"]
prognostic4 = data_cleaned4["Prognostic NPI"]


# Plotting the distribution of prognostic NPI
plt.figure()
plt.pie(prognostic1.value_counts(), labels=prognostic1.value_counts().index)
plt.title("Distribution of the Prognostic NPI for alive patients")
plt.show()

plt.figure()
plt.pie(prognostic2.value_counts(), labels=prognostic2.value_counts().index)
plt.title(
    "Distribution of the Prognostic NPI for patients whose death was unrelated to cancer"
)
plt.show()

plt.figure()
plt.pie(prognostic3.value_counts(), labels=prognostic3.value_counts().index)
plt.title("Distribution of the Prognostic NPI who died because of cancer")
plt.show()

plt.figure()
plt.pie(prognostic4.value_counts(), labels=prognostic4.value_counts().index)
plt.title(
    "Distribution of the Prognostic NPI for the patients without a known cause of death"
)
plt.show()
