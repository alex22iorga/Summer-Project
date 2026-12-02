import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


data = pd.read_excel(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "REVISED TUMOUR SIZE V11.xlsx"
    ),
    sheet_name="Sheet1",
)

data.to_csv(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "converted_file.csv"),
    index=False,
)


data = data.dropna()
data = data.copy()

# print(data.shape)
# print(data.columns)


# Columns 1: Patient ID - There are no duplicates
column_1 = data["Patient ID"]

# Check for the same ID multiple times
# duplicate_counts = data["Patient ID"].value_counts()
# duplicates_only = duplicate_counts[duplicate_counts > 1]
# print (len(duplicate_counts))
# print(len(duplicates_only))

# We can erase this column from the dataset
data = data.drop(columns=["Patient ID"])


# Columns 2: Year of diagnosis - looks fine
# column_2 = data["Year of diagnosis"]

# Check for inconsistent values
# print(column_2.unique())


# Columns 3: AGE - looks fine
# column_3 = data["AGE"]

# Check for inconsistent values
# print(column_3.unique())


# Columns 4: SIZE(CM) - check it
# column_4 = data["SIZE(CM)"]

# Check for inconsistent values
# print(column_4.unique())


# Columns 5: GRADE - looks fine
# column_5 = data["GRADE"]

# Check for inconsistent values
# print(column_5.unique())


# Columns 6 and 7: Regional nodes examined / positive (1988+) - deleted unwanted values
data = data[
    data["Regional nodes examined (1988+)"] >= data["Regional nodes positive (1988+)"]
]

# column_6 = data["Regional nodes examined (1988+)"]
# column_7 = data["Regional nodes positive (1988+)"]

# Check for inconsistent values
# print(column_6.unique())
# print(column_7.unique())


# Columns 8 and 9: Cause of death - deleted unwanted values
data = data[
    (
        (
            data["SEER cause-specific death classification"]
            == "Alive or dead of other cause"
        )
        & (
            data["SEER other cause of death classification"]
            == "Alive or dead due to cancer"
        )
    )
    | (
        (
            data["SEER cause-specific death classification"]
            == "Alive or dead of other cause"
        )
        & (
            data["SEER other cause of death classification"]
            == "Dead (attributable to causes other than this cancer dx)"
        )
    )
    | (
        (
            data["SEER cause-specific death classification"]
            == "Dead (attributable to this cancer dx)"
        )
        & (
            data["SEER other cause of death classification"]
            == "Alive or dead due to cancer"
        )
    )
]

# column_8 = data["SEER cause-specific death classification"]
# column_9 = data["SEER other cause of death classification"]

# Check for inconsistent values
# print(column_8.unique())
# print(column_9.unique())


# Columns 10: Survival months - looks fine
# column_10 = data["Survival months"]

# Check for inconsistent values
# print(column_10.unique())


# Columns 11: Year of follow-up recode - looks fine
# column_11 = data["Year of follow-up recode"]

# Check for inconsistent values
# print(column_11.unique())


# Columns 12: Radiation recode - looks fine
no_radiation = [
    "None/Unknown",
    "Recommended, unknown if administered",
    "Refused (1988+)",
]

yes_radiation = [
    "Radiation, NOS  method or source not specified",
    "Beam radiation",
    "Radioactive implants (includes brachytherapy) (1988+)",
    "Radioisotopes (1988+)",
    "Combination of beam with implants or isotopes",
]


def get_radiation(row):
    if row["Radiation recode"] in no_radiation:
        return "No"
    if row["Radiation recode"] in yes_radiation:
        return "Yes"
    else:
        return pd.NA


# Create the new column
data["Radiation Binary"] = data.apply(get_radiation, axis=1)
# Drop rows where is NA
data = data.dropna(subset=["Radiation Binary"])
# Drop column
data = data.drop(columns=["Radiation recode"])


# Columns 13: Chemotherapy recode (yes, no/unk) - looks fine
def get_chemotherapy(row):
    if row["Chemotherapy recode (yes, no/unk)"] == "No/Unknown":
        return "No"
    elif row["Chemotherapy recode (yes, no/unk)"] == "Yes":
        return "Yes"
    else:
        return pd.NA


# Create the new column
data["Chemotherapy Binary"] = data.apply(get_chemotherapy, axis=1)
# Drop rows where is NA
data = data.dropna(subset=["Chemotherapy Binary"])
# Drop column
data = data.drop(columns=["Chemotherapy recode (yes, no/unk)"])


# Columns 14: SURGERY - create a new column with recoded values
no_surgery_values = [
    "NO SURGERY9",
    "NO SURGERY",
    "9NO SURGERY",
    "7NO SURGERY",
    "NO SURGERY2",
    "6NO SURGERY",
    "NO SURGERY1",
]
delete_values = ["28", "18", "88", "98", "38", "76", "UNKNOWN"]
surgery = ["BCS WITH RE-EXCISION", "BCS ", "BCS", "19", "MASTECTOMY", "43", "75"]


def get_surgery_recode(row):
    if row["SURGERY"] in no_surgery_values:
        return "No"
    elif row["SURGERY"] in surgery:
        return "Yes"
    elif row["SURGERY"] in delete_values:
        return pd.NA
    else:
        return pd.NA


# Create the new column
data["Surgery Binary"] = data.apply(get_surgery_recode, axis=1)
# Drop rows where is NA
data = data.dropna(subset=["Surgery Binary"])
# Drop column
data = data.drop(columns=["SURGERY"])


# Columns 15: ER Status Recode Breast Cancer (1990+) - deleted unwanted values
# column_15 = data["ER Status Recode Breast Cancer (1990+)"]

# Check for inconsistent values
# print(column_15.unique())
data = data[data["ER Status Recode Breast Cancer (1990+)"] != "Borderline/Unknown"]


# Columns 16: PR Status Recode Breast Cancer (1990+) - deleted unwanted values
# column_16 = data["PR Status Recode Breast Cancer (1990+)"]

# Check for inconsistent values
# print(column_16.unique())
data = data[data["PR Status Recode Breast Cancer (1990+)"] != "Borderline/Unknown"]


# Columns 17: Derived HER2 Recode (2010+) - deleted unwanted values
# column_17 = data["Derived HER2 Recode (2010+)"]

# Check for inconsistent values
# print(column_17.unique())

data = data[data["Derived HER2 Recode (2010+)"] != "Borderline/Unknown"]
mask_17 = (data["Year of diagnosis"] > 2009) & (
    data["Derived HER2 Recode (2010+)"].isin(["Recode not available"])
)
data = data[~mask_17]


# Columns 18: Breast Subtype (2010+) - deleted unwanted values
# column_18 = data["Breast Subtype (2010+)"]

# Check for inconsistent values
# print(column_18.unique())

data = data[data["Breast Subtype (2010+)"] != "Unknown"]
mask_18 = (data["Year of diagnosis"] > 2009) & (
    data["Breast Subtype (2010+)"].isin(["Recode not available"])
)
data = data[~mask_18]


# Checking if the changes were applied correctly in columns 17 and 18
# data1 = data[data["Year of diagnosis"] > 2009]
# data2 = data[data["Year of diagnosis"] <= 2009]
# print(data1["Derived HER2 Recode (2010+)"].unique())
# print(data2["Derived HER2 Recode (2010+)"].unique())
# print(data1["Breast Subtype (2010+)"].unique())
# print(data2["Breast Subtype (2010+)"].unique())


# After checking all the columns, we can see that the data is clean and ready for analysis.
data_cleaned = data.copy()

# Erase rows with missing values
data_cleaned = data_cleaned.dropna()

# How many rows do we have now? (we will use data_cleaned for further analysis)
# print(data_cleaned.shape)
# print(data_cleaned.columns)
