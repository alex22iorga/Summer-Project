import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()

# Selecting the relevant years for HER2
data_cleaned = data_cleaned[data_cleaned["Year of diagnosis"] > 2009]

# Create a list with unwanted values for HER2 Status
unwanted_values_her = ["Recode not available", "Borderline/Unknown"]

# Clean the dataset
data_cleaned = data_cleaned[
    ~data_cleaned["Derived HER2 Recode (2010+)"].isin(unwanted_values_her)
]


# Create a list with unwanted values for PR Status
unwanted_values_pr = ["Recode not available", "Borderline/Unknown"]

# Clean the dataset
data_cleaned = data_cleaned[
    ~data_cleaned["PR Status Recode Breast Cancer (1990+)"].isin(unwanted_values_pr)
]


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


# Create a new column with the PR score
def get_PR_score(row):
    pr = row["PR Status Recode Breast Cancer (1990+)"]
    if pr == "Negative":
        return 0
    elif pr == "Positive":
        return 1


data_cleaned["PR Score"] = data_cleaned.apply(get_PR_score, axis=1)


# Create a new column with the HER2 score
def get_HER2_score(row):
    her = row["Derived HER2 Recode (2010+)"]
    if her == "Negative":
        return 0
    elif her == "Positive":
        return 1


data_cleaned["HER2 Score"] = data_cleaned.apply(get_HER2_score, axis=1)


# Create a new column with the iNPI score.
def get_iNPI_score(row):
    return (
        row["Overall Grade"]
        + row["Lymph Node Score"]
        + 0.02 * row["Tumor_Size"]
        - row["PR Score"]
        + row["HER2 Score"]
    )


data_cleaned["iNPI"] = data_cleaned.apply(get_iNPI_score, axis=1)

iNPI_score = data_cleaned["iNPI"]


# We are now interested in the change of the number over the years.

# Creating a side by side list
list_with_year_avg_iNPI = (
    data_cleaned.groupby("Year of diagnosis")["iNPI"].agg(["mean"]).sort_index()
)

# Extracting the years and the average survival months
years = list_with_year_avg_iNPI.index.astype(int)
average_iNPI_year = list_with_year_avg_iNPI["mean"]

# Plotting the average survival months by year
plt.figure(figsize=(12, 6))
plt.plot(years, average_iNPI_year)
plt.xlabel("Year of Diagnosis")
plt.ylabel("Average iNPI")
plt.show()


# We can now do a similar analysis for the iNPI by age group.

# Creating a side by side list

# Step 1: Group by the age column and aggregate
list_with_age_avg_iNPI = (
    data_cleaned.groupby("Age recode with <1 year olds")["iNPI"]
    .agg(["mean"])
    .reset_index()  # reset index so the age column is a normal column again
)

# Extract numeric ages again (e.g. 0 for "<1 year olds", 1 for "1-4 years", etc.)
ages_numeric = (
    list_with_age_avg_iNPI["Age recode with <1 year olds"]
    .str.extract(r"(\d+)")
    .astype(int)
    .squeeze()
)

average_iNPI_age = list_with_age_avg_iNPI["mean"]

plt.figure(figsize=(12, 6))
plt.plot(ages_numeric, average_iNPI_age)
plt.xlabel("Age Group")
plt.ylabel("Average iNPI")
plt.show()


# We want to create categories of years.
# We are interested in the average of iNPI over these groups.

# Define the age groups
mask1 = data_cleaned["Year of diagnosis"].isin([2010, 2011, 2012, 2013])
mask2 = data_cleaned["Year of diagnosis"].isin([2014, 2015, 2016, 2017])
mask3 = data_cleaned["Year of diagnosis"].isin([2018, 2019, 2020])


# Compute and print average iNPI for each cohort
print("Average iNPI for cohort 2010–2013:", data_cleaned[mask1]["iNPI"].mean())
print("Average iNPI for cohort 2014–2017:", data_cleaned[mask2]["iNPI"].mean())
print("Average iNPI for cohort 2018–2020:", data_cleaned[mask3]["iNPI"].mean())


# We want to create 3 categories of age groups.
# We are interested in the change of the number over the years in the 3 age groups.

# Define the age groups
young_mask = data_cleaned["Age recode with <1 year olds"].isin(
    ["30-34 years", "35-39 years", "40-44 years"]
)
middle_aged_mask = data_cleaned["Age recode with <1 year olds"].isin(
    ["45-49 years", "50-59 years", "60-64 years", "65-69 years"]
)
older_mask = data_cleaned["Age recode with <1 year olds"].isin(
    ["70-74 years", "75-79 years", "80-84 years", "85+ years"]
)

# Extracting the years for each age group
year1 = data_cleaned[young_mask]["Year of diagnosis"]
year2 = data_cleaned[middle_aged_mask]["Year of diagnosis"]
year3 = data_cleaned[older_mask]["Year of diagnosis"]

# Group and mean tumor size for each group
avg_number_young = (
    data_cleaned[young_mask].groupby("Year of diagnosis")["iNPI"].mean().sort_index()
)
avg_number_middle = (
    data_cleaned[middle_aged_mask]
    .groupby("Year of diagnosis")["iNPI"]
    .mean()
    .sort_index()
)
avg_number_old = (
    data_cleaned[older_mask].groupby("Year of diagnosis")["iNPI"].mean().sort_index()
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
plt.ylabel("Average iNPI")
plt.title("Average iNPI by Year and Age Group")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


print("Average iNPI for younger group (30-44 years):")
print(avg_number_young.mean())
print("Average iNPI for middle-aged group (45-69 years):")
print(avg_number_middle.mean())
print("Average iNPI for older group (70+ years):")
print(avg_number_old.mean())


# We can be now assign each patient to one of 4 prognostic groups:
# Excellent 	iNPI  ≤ 2.4
# Good		iNPI > 2.4 and < 3.4
# Moderate	iNPI > 3.4 and < 5.4
# Poor		iNPI > 5.4


def get_prognostic_iNPI(row):
    iNPI_score = row["iNPI"]
    if iNPI_score <= 2.4:
        return "Excellent"
    elif 2.4 < iNPI_score < 3.4:
        return "Good"
    elif 3.4 < iNPI_score <= 5.4:
        return "Moderate"
    else:
        return "Poor"


data_cleaned = data_cleaned.copy()
data_cleaned["Prognostic iNPI"] = data_cleaned.apply(get_prognostic_iNPI, axis=1)

prognostic = data_cleaned["Prognostic iNPI"]

# Plotting the distribution of prognostic iNPI
plt.figure()
plt.pie(prognostic.value_counts(), labels=prognostic.value_counts().index)
plt.title("Distribution of the Prognostic iNPI")
plt.show()


# We now want to see how these prognostic groups change over the years


# 1. Define year cohorts
data_cleaned["Cohort"] = pd.cut(
    data_cleaned["Year of diagnosis"],
    bins=[2009, 2013, 2017, 2021],
    labels=["2010–13", "2014–17", "2018–20"],
)

# 2. Group by Cohort + Prognostic iNPI and pivot
cohort_counts = (
    data_cleaned.groupby(["Cohort", "Prognostic iNPI"]).size().unstack(fill_value=0)
)

# 3. Convert counts → proportions (each cohort sums to 1)
cohort_props = cohort_counts.div(cohort_counts.sum(axis=1), axis=0)

# 4. Plot the stacked bar chart
cohort_props.plot(
    kind="bar",
    stacked=True,
    figsize=(12, 6),
    color=["green", "orange", "blue", "red"],  # match your palette
)

plt.xlabel("4-Year Cohort")
plt.ylabel("Proportion of Patients")
plt.title("Prognostic iNPI Distribution by 5‑Year Cohort")
plt.legend(title="Prognostic Group")
plt.show()


# We are now interested in survival analysis

# Create column with the survived years
data_cleaned["Survived years"] = data_cleaned["Survival months"] / 12
survived_years = data_cleaned["Survival months"] / 12

prog_labels = ["Excellent", "Good", "Moderate", "Poor"]
max_months = 120
months = np.arange(0, max_months + 1)  # 0, 1, ..., 120
kmf = KaplanMeierFitter()

# 1) Crude step-curves, one plot per cohort
for cohort_label, df_cohort in data_cleaned.groupby("Cohort"):
    plt.figure(figsize=(6, 4))
    for prog in prog_labels:
        df_grp = df_cohort[df_cohort["Prognostic iNPI"] == prog]
        if df_grp.empty:
            continue
        surv_probs = [(df_grp["Survival months"] >= m).mean() for m in months]
        plt.step(months / 12, surv_probs, where="post", label=prog)

    # Mark 5‑ line
    plt.axvline(5, color="gray", linestyle="--")

    # Limit to 0–5 years
    plt.xlim(0, 5)
    plt.ylim(0, 1)

    plt.xlabel("Years since diagnosis")
    plt.ylabel("Proportion alive")
    plt.title(f"Crude Survival (monthly) — Cohort {cohort_label}")
    plt.legend(title="Prognostic iNPI")
    plt.tight_layout()
    plt.show()


# 2) Kaplan–Meier curves, one plot per cohort
for cohort_label, df_cohort in data_cleaned.groupby("Cohort"):
    plt.figure(figsize=(6, 4))
    for prog in prog_labels:
        df_grp = df_cohort[df_cohort["Prognostic iNPI"] == prog]
        if df_grp.empty:
            continue
        kmf.fit(
            durations=df_grp["Survived years"],
            event_observed=np.ones(len(df_grp)),
            label=prog,
        )
        kmf.plot_survival_function(ci_show=False)

    # Mark 5‑ line
    plt.axvline(5, color="gray", linestyle="--")

    # Limit to 0–5 years
    plt.xlim(0, 5)
    plt.ylim(0, 1)

    plt.xlabel("Years since diagnosis")
    plt.ylabel("Survival probability")
    plt.title(f"Kaplan–Meier — Cohort {cohort_label}")
    plt.legend(title="Prognostic iNPI")
    plt.tight_layout()
    plt.show()
