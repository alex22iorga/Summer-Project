import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde, lognorm, norm

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()


tumor_size = data_cleaned["SIZE(CM)"]


print(tumor_size.unique())


# Most probable tumor size
print(tumor_size.value_counts().head(5))

# Number of records for each group
tumor_size1 = tumor_size.value_counts().sort_index()
print(tumor_size1)


# Plotting the distribution of values
plt.figure(figsize=(12, 6))
tumor_size1.plot(kind="bar")
plt.xlabel("Tumor Size (cm)", fontsize=16, fontweight="bold")
plt.ylabel("Number of Records", fontsize=16, fontweight="bold")
plt.xticks(rotation=0, fontsize=12)  # keep age labels horizontal
plt.yticks(fontsize=12)
plt.tight_layout()
plt.show()


# We are now interested in the change of the number over the years.
# Extracting the 'Year of diagnosis' column
year = data_cleaned["Year of diagnosis"]

# Creating a side by side list with the year and the number of regional nodes positive
list_with_year_avg_size = (
    data_cleaned.groupby("Year of diagnosis")["SIZE(CM)"].agg(["mean"]).sort_index()
)

# Extracting the years and the average survival months
years = list_with_year_avg_size.index.astype(int)
average_tumor_size_year = list_with_year_avg_size["mean"]

# Plotting the average survival months by year
plt.figure(figsize=(12, 6))
plt.plot(years, average_tumor_size_year)
plt.xlabel("Year of Diagnosis", fontsize=20)
plt.ylabel("Average Tumor Size (cm)", fontsize=20)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.show()


# We can now do a similar analysis for the number by age group.
# Extracting the 'Year of diagnosis' column
age = data_cleaned["AGE"]

# Creating a side by side list with the year and the number of regional nodes positive

# Step 1: Group by the age column and aggregate
list_with_age_avg_size = (
    data_cleaned.groupby("AGE")["SIZE(CM)"]
    .agg(["mean"])
    .reset_index()  # reset index so the age column is a normal column again
)

# Extract numeric ages again (e.g. 0 for "<1 year olds", 1 for "1-4 years", etc.)
ages_numeric = list_with_age_avg_size["AGE"].str.extract(r"(\d+)").astype(int).squeeze()

average_size_age = list_with_age_avg_size["mean"]

plt.figure(figsize=(12, 6))
plt.plot(ages_numeric, average_size_age)
plt.xlabel("Age", fontsize=20)
plt.ylabel("Average Tumor Size (cm)", fontsize=20)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.show()


# We use Kernel‑Density Smoothing
kde = gaussian_kde(tumor_size, bw_method=0.2)  # tweak bw_method to control smoothness
x_grid = np.linspace(tumor_size.min() - 0.5, tumor_size.max() + 0.5, 500)
y_pdf = kde(x_grid)

# Find the mode of the distribution
mode_index = np.argmax(y_pdf)  # index of peak density
mode_value = x_grid[mode_index] / 10  # tumor size at that peak
print("Most probable tumor size:", mode_value, "cm")

# Plotting the estimated density
plt.plot(x_grid / 10, y_pdf)
plt.xlabel("Tumour size (cm)")
plt.ylabel("Estimated density")
plt.show()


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
avg_size_young = (
    data_cleaned[young_mask]
    .groupby("Year of diagnosis")["SIZE(CM)"]
    .mean()
    .sort_index()
)
avg_size_middle = (
    data_cleaned[middle_aged_mask]
    .groupby("Year of diagnosis")["SIZE(CM)"]
    .mean()
    .sort_index()
)
avg_size_old = (
    data_cleaned[older_mask]
    .groupby("Year of diagnosis")["SIZE(CM)"]
    .mean()
    .sort_index()
)

# Plot
plt.figure(figsize=(12, 6))
plt.plot(
    avg_size_young.index, avg_size_young.values, label="Younger (30–44)", color="blue"
)
plt.plot(
    avg_size_middle.index,
    avg_size_middle.values,
    label="Middle-aged (45–69)",
    color="orange",
)
plt.plot(avg_size_old.index, avg_size_old.values, label="Older (70+)", color="green")

plt.xlabel("Year of Diagnosis")
plt.ylabel("Average Tumor Size")
plt.title("Average Tumor Size by Year and Age Group")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


print("Average tumor size for younger group (30-44 years):")
print(avg_size_young.mean())
print("Average tumor size for middle-aged group (45-69 years):")
print(avg_size_middle.mean())
print("Average tumor size for older group (70+ years):")
print(avg_size_old.mean())


# We want to create categories of age groups.
# We are interested in the change of the number over the years in the age groups.

# Define the age groups
mask1 = data_cleaned["AGE"].isin(["30-34 "])
mask2 = data_cleaned["AGE"].isin(["35-39 "])
mask3 = data_cleaned["AGE"].isin(["40-44 "])
mask4 = data_cleaned["AGE"].isin(["45-49 "])
mask5 = data_cleaned["AGE"].isin(["50-54 "])
mask6 = data_cleaned["AGE"].isin(["55-59 "])
mask7 = data_cleaned["AGE"].isin(["60-64 "])
mask8 = data_cleaned["AGE"].isin(["65-69 "])
mask9 = data_cleaned["AGE"].isin(["70-74 "])
mask10 = data_cleaned["AGE"].isin(["75-79 "])
mask11 = data_cleaned["AGE"].isin(["80-84 "])
mask12 = data_cleaned["AGE"].isin(["85-89 "])
mask13 = data_cleaned["AGE"].isin(["90+ "])


# Extracting the years for each age group
year1 = data_cleaned[mask1]["Year of diagnosis"]
year2 = data_cleaned[mask2]["Year of diagnosis"]
year3 = data_cleaned[mask3]["Year of diagnosis"]
year4 = data_cleaned[mask4]["Year of diagnosis"]
year5 = data_cleaned[mask5]["Year of diagnosis"]
year6 = data_cleaned[mask6]["Year of diagnosis"]
year7 = data_cleaned[mask7]["Year of diagnosis"]
year8 = data_cleaned[mask8]["Year of diagnosis"]
year9 = data_cleaned[mask9]["Year of diagnosis"]
year10 = data_cleaned[mask10]["Year of diagnosis"]
year11 = data_cleaned[mask11]["Year of diagnosis"]
year12 = data_cleaned[mask12]["Year of diagnosis"]
year13 = data_cleaned[mask13]["Year of diagnosis"]


# Group and mean tumor size for each group
avg_size1 = (
    data_cleaned[mask1].groupby("Year of diagnosis")["SIZE(CM)"].mean().sort_index()
)
avg_size2 = (
    data_cleaned[mask2].groupby("Year of diagnosis")["SIZE(CM)"].mean().sort_index()
)
avg_size3 = (
    data_cleaned[mask3].groupby("Year of diagnosis")["SIZE(CM)"].mean().sort_index()
)
avg_size4 = (
    data_cleaned[mask4].groupby("Year of diagnosis")["SIZE(CM)"].mean().sort_index()
)
avg_size5 = (
    data_cleaned[mask5].groupby("Year of diagnosis")["SIZE(CM)"].mean().sort_index()
)
avg_size6 = (
    data_cleaned[mask6].groupby("Year of diagnosis")["SIZE(CM)"].mean().sort_index()
)
avg_size7 = (
    data_cleaned[mask7].groupby("Year of diagnosis")["SIZE(CM)"].mean().sort_index()
)
avg_size8 = (
    data_cleaned[mask8].groupby("Year of diagnosis")["SIZE(CM)"].mean().sort_index()
)
avg_size9 = (
    data_cleaned[mask9].groupby("Year of diagnosis")["SIZE(CM)"].mean().sort_index()
)
avg_size10 = (
    data_cleaned[mask10].groupby("Year of diagnosis")["SIZE(CM)"].mean().sort_index()
)
avg_size11 = (
    data_cleaned[mask11].groupby("Year of diagnosis")["SIZE(CM)"].mean().sort_index()
)
avg_size12 = (
    data_cleaned[mask12].groupby("Year of diagnosis")["SIZE(CM)"].mean().sort_index()
)
avg_size13 = (
    data_cleaned[mask13].groupby("Year of diagnosis")["SIZE(CM)"].mean().sort_index()
)


colors = [
    "#e6194b",
    "#3cb44b",
    "#ffe119",
    "#0082c8",
    "#f58231",
    "#911eb4",
    "#46f0f0",
    "#f032e6",
    "#d2f53c",
    "#a06161",
    "#101414",
    "#fabebe",
    "#008080",
]

# Plot
plt.figure(figsize=(12, 6))
plt.plot(avg_size1.index, avg_size1.values, color=colors[0], label="(30–34)")
plt.plot(avg_size2.index, avg_size2.values, color=colors[1], label="(35–39)")
plt.plot(avg_size3.index, avg_size3.values, color=colors[2], label="(40–44)")
plt.plot(avg_size4.index, avg_size4.values, color=colors[3], label="(45–49)")
plt.plot(avg_size5.index, avg_size5.values, color=colors[4], label="(50–54)")
plt.plot(avg_size6.index, avg_size6.values, color=colors[5], label="(55–59)")
plt.plot(avg_size7.index, avg_size7.values, color=colors[6], label="(60–64)")
plt.plot(avg_size8.index, avg_size8.values, color=colors[7], label="(65–69)")
plt.plot(avg_size9.index, avg_size9.values, color=colors[8], label="(70–74)")
plt.plot(avg_size10.index, avg_size10.values, color=colors[9], label="(75–79)")
plt.plot(avg_size11.index, avg_size11.values, color=colors[10], label="(80–84)")
plt.plot(avg_size12.index, avg_size12.values, color=colors[11], label="(85-89)")
plt.plot(avg_size13.index, avg_size13.values, color=colors[12], label="(90+)")


plt.xlabel("Year of Diagnosis", fontsize=20)
plt.ylabel("Average Tumor Size (cm)", fontsize=20)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.xlim(1992, 2026)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.show()
