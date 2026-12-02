import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()


grade = data_cleaned["GRADE"]

# Plotting the distribution of grades - I changed pd.NA to 0 for plotting purposes
plt.figure()
plt.pie(grade.value_counts(), labels=grade.value_counts().index)
# plt.title("Distribution of Grade of Cancer")
plt.show()


print(grade.unique())

# Number of records for each group
grade1 = grade.value_counts().sort_index()
print(grade1)

# How many records are NA?
print(data_cleaned["GRADE"].isna().sum())

# Drop rows where "Overall Grade" is NA
data_cleaned = data_cleaned.dropna(subset=["GRADE"])
grade_clean = data_cleaned["GRADE"]


print(grade_clean.unique())
print(np.prod(grade_clean.shape))  # We still have 98.3% of the data

print(np.prod(grade.shape))  # We still have 98.3% of the data


# We are now interested in the change of the grade over the years.

# Extracting the 'Year of diagnosis' column
year = data_cleaned["Year of diagnosis"]

# Creating a side by side list with the year and the number of regional nodes positive
list_with_year_avg_grade = (
    data_cleaned.groupby("Year of diagnosis")["GRADE"].agg(["mean"]).sort_index()
)

# Extracting the years and the average survival months
years = list_with_year_avg_grade.index.astype(int)
average_grade_year = list_with_year_avg_grade["mean"]

# Plotting the average survival months by year
plt.figure(figsize=(12, 6))
plt.plot(years, average_grade_year)
plt.xlabel("Year of Diagnosis")
plt.ylabel("Average Grade of Cancer")
plt.show()

# SAY SOMETHING ABOUT THE PLOT


# We can now do a similar analysis for the grade by age group.

# Extracting the 'Year of diagnosis' column
age = data_cleaned["AGE"]

# Creating a side by side list with the year and the number of regional nodes positive

# Step 1: Group by the age column and aggregate
list_with_age_avg_grade = (
    data_cleaned.groupby("AGE")["GRADE"]
    .agg(["mean"])
    .reset_index()  # reset index so the age column is a normal column again
)

# Extract numeric ages again (e.g. 0 for "<1 year olds", 1 for "1-4 years", etc.)
ages_numeric = (
    list_with_age_avg_grade["AGE"].str.extract(r"(\d+)").astype(int).squeeze()
)

average_grade_age = list_with_age_avg_grade["mean"]

plt.figure(figsize=(12, 6))
plt.plot(ages_numeric, average_grade_age)
plt.xlabel("Age Group")
plt.ylabel("Average Grade of Cancer")
plt.show()

# SAY SOMETHING ABOUT THE PLOT


# We want to create 3 categories of age groups.
# We are interested in the change of the number over the years in the 3 age groups.

# Define the age groups
young_mask = data_cleaned["AGE"].isin(["30-34 ", "35-39 ", "40-44 "])
middle_aged_mask = data_cleaned["AGE"].isin(["45-49 ", "50-59 ", "60-64 ", "65-69 "])
older_mask = data_cleaned["AGE"].isin(["70-74 ", "75-79 ", "80-84 ", "85-89 ", "90+ "])

# Extracting the years for each age group
year1 = data_cleaned[young_mask]["Year of diagnosis"]
year2 = data_cleaned[middle_aged_mask]["Year of diagnosis"]
year3 = data_cleaned[older_mask]["Year of diagnosis"]

# Group and mean tumor size for each group
avg_number_young = (
    data_cleaned[young_mask].groupby("Year of diagnosis")["GRADE"].mean().sort_index()
)
avg_number_middle = (
    data_cleaned[middle_aged_mask]
    .groupby("Year of diagnosis")["GRADE"]
    .mean()
    .sort_index()
)
avg_number_old = (
    data_cleaned[older_mask].groupby("Year of diagnosis")["GRADE"].mean().sort_index()
)

# Plot
plt.figure(figsize=(12, 6))
plt.plot(
    avg_number_young.index,
    avg_number_young.values,
    label="Younger (30–44)",
    color="blue",
)
plt.plot(
    avg_number_middle.index,
    avg_number_middle.values,
    label="Middle-aged (45–69)",
    color="orange",
)
plt.plot(
    avg_number_old.index, avg_number_old.values, label="Older (70+)", color="green"
)

plt.xlabel("Year of Diagnosis")
plt.ylabel("Average Grade of Cancer")
# plt.title("Average Grade of Cancer by Year and Age Group")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


print("Average number of nodes for younger group (30-44 years):")
print(avg_number_young.mean())
print("Average number of nodes for middle-aged group (45-69 years):")
print(avg_number_middle.mean())
print("Average number of nodes for older group (70+ years):")
print(avg_number_old.mean())
