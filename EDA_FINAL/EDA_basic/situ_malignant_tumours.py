import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()

# Get the column
tumour_number = data_cleaned["Total number of in situ/malignant tumors for patient"]

# Check for inconsistent values - looks fine
print(tumour_number.unique())

# Number of records for each age group
tumour_number1 = tumour_number.value_counts().sort_index()
print(tumour_number1)


# Plotting the distribution
plt.figure(figsize=(12, 6))
tumour_number1.plot(kind="bar")
plt.xlabel("Number of situ/malignant tumours")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.title("Distribution of the total number of situ/malignant tumours")
plt.show()


# We now want to check the most common survival periods.
print(tumour_number.value_counts().head(20))


# We are now interested in the change of surival months over the years.

# Extracting the 'Year of diagnosis' column
year = data_cleaned["Year of diagnosis"]

# Creating a side by side list with the year and the number of tumours
list_with_year_avg_survival = (
    data_cleaned.groupby("Year of diagnosis")[
        "Total number of in situ/malignant tumors for patient"
    ]
    .agg(["mean"])
    .sort_index()
)

# Extracting the years and the average survival months
years = list_with_year_avg_survival.index.astype(int)
average_number_year = list_with_year_avg_survival["mean"]

# Plotting the average survival months by year
plt.figure(figsize=(12, 6))
plt.plot(years, average_number_year)
plt.xlabel("Year of Diagnosis")
plt.ylabel("Tumour number")
plt.title("Average number of tumours by Year")
plt.legend()
plt.tight_layout()
plt.show()


# We can now do a similar analysis by age groups.

# Extracting the 'Year of diagnosis' column
age = data_cleaned["Age recode with <1 year olds"]

# Creating a side by side list with the year and the number of tumours

# Step 1: Group by the age column and aggregate
list_with_age_avg_number = (
    data_cleaned.groupby("Age recode with <1 year olds")[
        "Total number of in situ/malignant tumors for patient"
    ]
    .agg(["mean"])
    .reset_index()  # reset index so the age column is a normal column again
)

# Extract numeric ages again (e.g. 0 for "<1 year olds", 1 for "1-4 years", etc.)
ages_numeric = (
    list_with_age_avg_number["Age recode with <1 year olds"]
    .str.extract(r"(\d+)")
    .astype(int)
    .squeeze()
)

average_number_age = list_with_age_avg_number["mean"]

plt.figure(figsize=(12, 6))
plt.plot(ages_numeric, average_number_age)
plt.xlabel("Age Group")
plt.ylabel("Tumour number")
plt.title("Average number of tumours by Age Group")
plt.legend()
plt.show()
