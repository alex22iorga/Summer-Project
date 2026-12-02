import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()


# NPI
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
        row["GRADE"] + row["Lymph Node Score"] + 0.2 * row["SIZE(CM)"], 2
    )


data_cleaned["NPI"] = data_cleaned.apply(get_npi_score, axis=1)


# We can be now assign each patient to one of 4 prognostic groups:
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


# When doing the distribution, we only care about the patients that are not alive at last contact.

# Filter rows
filtered_data = data_cleaned[
    (
        data_cleaned["SEER cause-specific death classification"]
        != "Alive or dead of other cause"
    )
    | (
        data_cleaned["SEER other cause of death classification"]
        != "Alive or dead due to cancer"
    )
]


# Get the "Survival months" column from the filtered data
survival_months = filtered_data["Survival months"]

# Check for inconsistent values
print(survival_months.unique())

# Number of records for each age group
survival_months1 = survival_months.value_counts().sort_index()
print(survival_months1)


# Plotting the distribution of survival months values
plt.figure(figsize=(12, 6))
survival_months1.plot(kind="bar")
plt.xlabel("Survival Months - deceased patients")
plt.ylabel("Number of Records")
plt.title("Distribution of Survival Months Values")
plt.show()


# We now want to check the most common survival periods.
print(survival_months.value_counts().head(20))


# We are now interested in the change of surival months by age group.


# Extracting the 'Year of diagnosis' column
age = filtered_data["AGE"]

# Creating a side by side list with the year and the survival months of patients

# Step 1: Group by the age column and aggregate
list_with_age_avg_survival = (
    filtered_data.groupby("AGE")["Survival months"]
    .agg(["mean"])
    .reset_index()  # reset index so the age column is a normal column again
)

# Extract numeric ages again (e.g. 0 for "<1 year olds", 1 for "1-4 years", etc.)
ages_numeric = (
    list_with_age_avg_survival["AGE"].str.extract(r"(\d+)").astype(int).squeeze()
)

average_survival_months_age = list_with_age_avg_survival["mean"]

plt.figure(figsize=(12, 6))
plt.plot(ages_numeric, average_survival_months_age)
plt.xlabel("Age (years)", fontsize=20)
plt.ylabel("Survival (months)", fontsize=20)
# plt.title("Average Survival by Age Group")
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.legend()
plt.show()

print("ALEX")


# We now check the distribution for alive patients.
# Filter rows where "Year of death recode" is "alive at last contact"
# Filter rows
filtered_data1 = data_cleaned[
    (
        data_cleaned["SEER cause-specific death classification"]
        == "Alive or dead of other cause"
    )
    & (
        data_cleaned["SEER other cause of death classification"]
        == "Alive or dead due to cancer"
    )
]

# Get the "Survival months" column from the filtered data
survival_months_new = filtered_data1["Survival months"]

# Check for inconsistent values
print(survival_months_new.unique())

# Number of records for each age group
survival_months1_new = survival_months_new.value_counts().sort_index()
print(survival_months1_new)


# Plotting the distribution of survival months values
plt.figure(figsize=(12, 6))
survival_months1_new.plot(kind="bar")
plt.xlabel("Survival Months - alive patients")
plt.ylabel("Number of Records")
plt.title("Distribution of Survival Months Values")
plt.show()


# We now want to check the most common survival periods.
print(survival_months_new.value_counts().head(20))

print("ALEX")

# We now check the distribution for all patients.

# Get the "Survival months" column from the filtered data
survival_months_total = data_cleaned["Survival months"]

# Check for inconsistent values
print(survival_months_total.unique())

# Number of records for each age group
survival_months1_total = survival_months_total.value_counts().sort_index()
print(survival_months1_total)


# Plotting the distribution of survival months values
plt.figure(figsize=(12, 6))
survival_months1_total.plot(kind="bar")
plt.xlabel("Survival Months - all patients")
plt.ylabel("Number of Records")
plt.title("Distribution of Survival Months Values")
plt.show()


# We now want to check the most common survival periods.
print(survival_months_total.value_counts().head(20))
