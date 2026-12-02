import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()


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

# Group and mean number of positive lymph nodes for each group
avg_size1 = (
    data_cleaned[mask1]
    .groupby("Year of diagnosis")["Lymph Node Score"]
    .mean()
    .sort_index()
)
avg_size2 = (
    data_cleaned[mask2]
    .groupby("Year of diagnosis")["Lymph Node Score"]
    .mean()
    .sort_index()
)
avg_size3 = (
    data_cleaned[mask3]
    .groupby("Year of diagnosis")["Lymph Node Score"]
    .mean()
    .sort_index()
)
avg_size4 = (
    data_cleaned[mask4]
    .groupby("Year of diagnosis")["Lymph Node Score"]
    .mean()
    .sort_index()
)
avg_size5 = (
    data_cleaned[mask5]
    .groupby("Year of diagnosis")["Lymph Node Score"]
    .mean()
    .sort_index()
)
avg_size6 = (
    data_cleaned[mask6]
    .groupby("Year of diagnosis")["Lymph Node Score"]
    .mean()
    .sort_index()
)
avg_size7 = (
    data_cleaned[mask7]
    .groupby("Year of diagnosis")["Lymph Node Score"]
    .mean()
    .sort_index()
)
avg_size8 = (
    data_cleaned[mask8]
    .groupby("Year of diagnosis")["Lymph Node Score"]
    .mean()
    .sort_index()
)
avg_size9 = (
    data_cleaned[mask9]
    .groupby("Year of diagnosis")["Lymph Node Score"]
    .mean()
    .sort_index()
)
avg_size10 = (
    data_cleaned[mask10]
    .groupby("Year of diagnosis")["Lymph Node Score"]
    .mean()
    .sort_index()
)
avg_size11 = (
    data_cleaned[mask11]
    .groupby("Year of diagnosis")["Lymph Node Score"]
    .mean()
    .sort_index()
)
avg_size12 = (
    data_cleaned[mask12]
    .groupby("Year of diagnosis")["Lymph Node Score"]
    .mean()
    .sort_index()
)
avg_size13 = (
    data_cleaned[mask13]
    .groupby("Year of diagnosis")["Lymph Node Score"]
    .mean()
    .sort_index()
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
plt.ylabel("Average Lymph Node Score", fontsize=20)
# plt.title("Average Lymph Node Score by Year and Age Group")
plt.legend()
plt.grid(True)
plt.xlim(1992, 2026)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.tight_layout()
plt.show()
