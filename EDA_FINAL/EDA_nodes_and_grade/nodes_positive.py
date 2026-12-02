import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()

# Extracting the 'regional nodes positive' column
number_limph = data_cleaned["Regional nodes positive (1988+)"]

# Check for inconsistent values - They look fine.
print(number_limph.unique())

# Number of records for each group
number_limph1 = number_limph.value_counts().sort_index()
print(number_limph1)

# Plotting the distribution of values
plt.figure(figsize=(12, 6))
number_limph1.plot(kind="bar")
plt.xlabel("Number of Regional Nodes Positive")
plt.ylabel("Number of Records")
plt.title("Distribution of Age Values")
plt.xticks(rotation=0)  # keep age labels horizontal
plt.tight_layout()
plt.show()

# We can see that the distribution is close to a normal distrubution,
# with a peak around zero (as expected).


# We are now interested in the change of the number over the years.


# Extracting the 'Year of diagnosis' column
year = data_cleaned["Year of diagnosis"]

# Creating a side by side list with the year and the number of regional nodes positive
list_with_year_avg_number = (
    data_cleaned.groupby("Year of diagnosis")["Regional nodes positive (1988+)"]
    .agg(["mean"])
    .sort_index()
)

# Extracting the years and the average survival months
years = list_with_year_avg_number.index.astype(int)
average_number_limph_year = list_with_year_avg_number["mean"]

# Plotting the average survival months by year
plt.figure(figsize=(12, 6))
plt.plot(years, average_number_limph_year)
plt.xlabel("Year of Diagnosis")
plt.ylabel("Number of Regional Nodes Positive")
plt.show()

# Decent plot I suppose.


# Percentage of pacients with positive nodes vs Year of diagnosis
positive_nodes = data_cleaned["Regional nodes positive (1988+)"] > 0
positive_counts = positive_nodes.groupby(data_cleaned["Year of diagnosis"]).sum()

# Count total number of patients by year
total_counts = data_cleaned.groupby("Year of diagnosis").size()

# Calculate percentage
positive_percentage = (positive_counts / total_counts) * 100

# Plotting the distribution
plt.figure(figsize=(12, 6))
positive_percentage.plot(kind="bar")
plt.xlabel("Year of Diagnosis", fontsize=20)
plt.ylabel("Percentage of Patients with Positive Nodes (%)", fontsize=16)
plt.xticks(fontsize=11)
plt.yticks(fontsize=12)
plt.title("Yearly Percentage of Patients with Positive Lymph Nodes")
plt.show()


# We can now do a similar analysis for the number by age group.

# Extracting the 'Year of diagnosis' column
age = data_cleaned["AGE"]

# Creating a side by side list with the year and the number of regional nodes positive

# Step 1: Group by the age column and aggregate
list_with_age_avg_number = (
    data_cleaned.groupby("AGE")["Regional nodes positive (1988+)"]
    .agg(["mean"])
    .reset_index()  # reset index so the age column is a normal column again
)

# Extract numeric ages again (e.g. 0 for "<1 year olds", 1 for "1-4 years", etc.)
ages_numeric = (
    list_with_age_avg_number["AGE"].str.extract(r"(\d+)").astype(int).squeeze()
)

average_number_age = list_with_age_avg_number["mean"]

plt.figure(figsize=(12, 6))
plt.plot(ages_numeric, average_number_age)
plt.xlabel("Age Group")
plt.ylabel("Number of Regional Nodes Positive")
plt.show()

# I assume it's a decent plot.


# We want to create 3 categories of age groups.
# We are interested in the change of the number over the years in the 3 age groups.

# Define the age groups
young_mask = data_cleaned["AGE"].isin(["30-34 ", "35-39 ", "40-44 "])
middle_aged_mask = data_cleaned["AGE"].isin(["45-49 ", "50-59 ", "60-64 ", "65-69 "])
older_mask = data_cleaned["AGE"].isin(["70-74 ", "75-79 ", "80-84 ", "85-89", "90+ "])

# Extracting the years for each age group
year1 = data_cleaned[young_mask]["Year of diagnosis"]
year2 = data_cleaned[middle_aged_mask]["Year of diagnosis"]
year3 = data_cleaned[older_mask]["Year of diagnosis"]

# Group and mean tumor size for each group
avg_number_young = (
    data_cleaned[young_mask]
    .groupby("Year of diagnosis")["Regional nodes positive (1988+)"]
    .mean()
    .sort_index()
)
avg_number_middle = (
    data_cleaned[middle_aged_mask]
    .groupby("Year of diagnosis")["Regional nodes positive (1988+)"]
    .mean()
    .sort_index()
)
avg_number_old = (
    data_cleaned[older_mask]
    .groupby("Year of diagnosis")["Regional nodes positive (1988+)"]
    .mean()
    .sort_index()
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
plt.ylabel("Average Number of Regional Nodes Positive")
plt.title("Average Number of Nodes by Year and Age Group")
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
