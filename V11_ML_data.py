import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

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


# Columns 2: Added at the end of the document


# Columns 3: AGE - create a new column with the approximate age
def get_age_approx(row):
    age = row["AGE"]
    if age == "30-34 ":
        return 32.5
    elif age == "35-39 ":
        return 37.5
    elif age == "40-44 ":
        return 42.5
    elif age == "45-49 ":
        return 47.5
    elif age == "50-54 ":
        return 52.5
    elif age == "55-59 ":
        return 57.5
    elif age == "60-64 ":
        return 62.5
    elif age == "65-69 ":
        return 67.5
    elif age == "70-74 ":
        return 72.5
    elif age == "75-79 ":
        return 77.5
    elif age == "80-84 ":
        return 82.5
    elif age == "85-89 ":
        return 87.5
    elif age == "90+ ":
        return 90
    else:
        return pd.NA


# Create the new column
data["Age approximation"] = data.apply(get_age_approx, axis=1)
# Drop rows where "Overall Grade" is NA
data = data.dropna(subset=["Age approximation"])
# Convert it to numeric
data["Age approximation"] = pd.to_numeric(data["Age approximation"])
# Drop column
data = data.drop(columns=["AGE"])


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


# Make the cause of death binary
# Create the functions for binary
def get_specific_death_classification(row):
    if (
        row["SEER cause-specific death classification"]
        == "Dead (attributable to this cancer dx)"
    ):
        return 1
    elif (
        row["SEER cause-specific death classification"]
        == "Alive or dead of other cause"
    ):
        return 0
    else:
        return pd.NA


def get_other_death_classification(row):
    if (
        row["SEER other cause of death classification"]
        == "Dead (attributable to causes other than this cancer dx)"
    ):
        return 1
    elif (
        row["SEER other cause of death classification"] == "Alive or dead due to cancer"
    ):
        return 0
    else:
        return pd.NA


# Create the new columns
data["SEER cause-specific death classification binary"] = data.apply(
    get_specific_death_classification, axis=1
)
data["SEER other cause of death classification binary"] = data.apply(
    get_other_death_classification, axis=1
)
# Drop rows where is NA
data = data.dropna(subset=["SEER cause-specific death classification binary"])
data = data.dropna(subset=["SEER other cause of death classification binary"])
# Convert it to numeric
data["SEER cause-specific death classification binary"] = pd.to_numeric(
    data["SEER cause-specific death classification binary"]
)
data["SEER other cause of death classification binary"] = pd.to_numeric(
    data["SEER other cause of death classification binary"]
)
# Drop column
data = data.drop(columns=["SEER cause-specific death classification"])
data = data.drop(columns=["SEER other cause of death classification"])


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
        return 0
    if row["Radiation recode"] in yes_radiation:
        return 1
    else:
        return pd.NA


# Create the new column
data["Radiation Binary"] = data.apply(get_radiation, axis=1)
# Drop rows where is NA
data = data.dropna(subset=["Radiation Binary"])
# Convert it to numeric
data["Radiation Binary"] = pd.to_numeric(data["Radiation Binary"])
# Drop column
data = data.drop(columns=["Radiation recode"])


# Columns 13: Chemotherapy recode (yes, no/unk) - looks fine
def get_chemotherapy(row):
    if row["Chemotherapy recode (yes, no/unk)"] == "No/Unknown":
        return 0
    elif row["Chemotherapy recode (yes, no/unk)"] == "Yes":
        return 1
    else:
        return pd.NA


# Create the new column
data["Chemotherapy Binary"] = data.apply(get_chemotherapy, axis=1)
# Drop rows where is NA
data = data.dropna(subset=["Chemotherapy Binary"])
# Convert it to numeric
data["Chemotherapy Binary"] = pd.to_numeric(data["Chemotherapy Binary"])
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
        return 0
    elif row["SURGERY"] in surgery:
        return 1
    elif row["SURGERY"] in delete_values:
        return pd.NA
    else:
        return pd.NA


# Create the new column
data["Surgery Binary"] = data.apply(get_surgery_recode, axis=1)
# Drop rows where is NA
data = data.dropna(subset=["Surgery Binary"])
# Convert it to numeric
data["Surgery Binary"] = pd.to_numeric(data["Surgery Binary"])
# Drop column
data = data.drop(columns=["SURGERY"])


# Columns 15: ER Status Recode Breast Cancer (1990+) - made it binary
def get_ER_classification(row):
    if row["ER Status Recode Breast Cancer (1990+)"] == "Positive":
        return 1
    elif row["ER Status Recode Breast Cancer (1990+)"] == "Negative":
        return 0
    else:
        return pd.NA


# Create the new column
data["ER Status Recode Breast Cancer (1990+) binary"] = data.apply(
    get_ER_classification, axis=1
)
# Drop rows where is NA
data = data.dropna(subset=["ER Status Recode Breast Cancer (1990+) binary"])
# Convert it to numeric
data["ER Status Recode Breast Cancer (1990+) binary"] = pd.to_numeric(
    data["ER Status Recode Breast Cancer (1990+) binary"]
)
# Drop column
data = data.drop(columns=["ER Status Recode Breast Cancer (1990+)"])


# Columns 16: PR Status Recode Breast Cancer (1990+) - made it binary
def get_PR_classification(row):
    if row["PR Status Recode Breast Cancer (1990+)"] == "Positive":
        return 1
    elif row["PR Status Recode Breast Cancer (1990+)"] == "Negative":
        return 0
    else:
        return pd.NA


# Create the new column
data["PR Status Recode Breast Cancer (1990+) binary"] = data.apply(
    get_PR_classification, axis=1
)
# Drop rows where is NA
data = data.dropna(subset=["PR Status Recode Breast Cancer (1990+) binary"])
# Convert it to numeric
data["PR Status Recode Breast Cancer (1990+) binary"] = pd.to_numeric(
    data["PR Status Recode Breast Cancer (1990+) binary"]
)
# Drop column
data = data.drop(columns=["PR Status Recode Breast Cancer (1990+)"])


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


# Columns 2: Year of diagnosis - looks fine
def get_year_diagnosis(row):
    alex = row["Year of diagnosis"]
    if 1992 <= alex < 1994:
        return 0
    elif 1994 <= alex < 1996:
        return 1
    elif 1996 <= alex < 1998:
        return 2
    elif 1998 <= alex < 2000:
        return 3
    elif 2000 <= alex < 2002:
        return 4
    elif 2002 <= alex < 2004:
        return 5
    elif 2004 <= alex < 2006:
        return 6
    elif 2006 <= alex < 2008:
        return 7
    elif 2008 <= alex < 2010:
        return 8
    elif 2010 <= alex < 2012:
        return 9
    elif 2012 <= alex < 2014:
        return 10
    elif 2014 <= alex < 2016:
        return 11
    elif 2016 <= alex < 2018:
        return 12
    elif 2018 <= alex < 2020:
        return 13
    elif 2020 <= alex < 2022:
        return 14
    elif 2022 <= alex < 2024:
        return 15
    else:
        return pd.NA


# Create the new column
data["Year of diagnosis grouped"] = data.apply(get_year_diagnosis, axis=1)
# Drop rows where is NA
data = data.dropna(subset=["Year of diagnosis grouped"])


# Erase columns not known at the moment of diagnosis
delete_columns = [
    "SEER cause-specific death classification binary",
    "SEER other cause of death classification binary",
    "Year of follow-up recode",
    "Derived HER2 Recode (2010+)",
    "Breast Subtype (2010+)",
]
data = data.drop(columns=delete_columns)


# After checking all the columns, we can see that the data is clean and ready for analysis.
data_cleaned = data.copy()

# Erase rows with missing values
data_cleaned = data_cleaned.dropna()

# How many rows do we have now? (we will use data_cleaned for further analysis)

# print(data_cleaned.shape)
# print(data_cleaned.columns)
# print(data_cleaned.dtypes)
