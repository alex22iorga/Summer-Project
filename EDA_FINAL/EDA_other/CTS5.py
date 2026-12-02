import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()

data_cleaned = data_cleaned[
    (data_cleaned["ER Status Recode Breast Cancer (1990+)"] == "Positive")
]


# Create a new column with the nodes value
def get_nodes(row):
    alex = row["Regional nodes positive (1988+)"]
    if alex == 0:
        return 0
    elif alex == 1:
        return 1
    elif 2 <= alex <= 3:
        return 2
    elif 4 <= alex <= 9:
        return 3
    else:  # alex > 9
        return 4


data_cleaned = data_cleaned.copy()
data_cleaned["Nodes score"] = data_cleaned.apply(get_nodes, axis=1)


# Create a new Tumor_Size_new column based on year
def get_tumor_size_new(row):
    if row["Tumor_Size"] <= 30:
        return row["Tumor_Size"]
    else:
        return 30


data_cleaned["Tumor_Size_new"] = data_cleaned.apply(get_tumor_size_new, axis=1)


# Create a new column with the approximate age age
def get_age_approx(row):
    age = row["Age recode with <1 year olds"]
    if age == "30-34 years":
        return 32.5
    if age == "35-39 years":
        return 37.5
    if age == "40-44 years":
        return 42.5
    if age == "45-49 years":
        return 47.5
    if age == "50-54 years":
        return 52.5
    if age == "55-59 years":
        return 57.5
    if age == "60-64 years":
        return 62.5
    if age == "65-69 years":
        return 67.5
    if age == "70-74 years":
        return 72.5
    if age == "75-79 years":
        return 77.5
    if age == "80-84 years":
        return 82.5
    if age == "85+ years":
        return 85


data_cleaned["Age approximation"] = data_cleaned.apply(get_age_approx, axis=1)


# Create a new column with the CTS5 score.
def get_CTS5_score(row):
    return 0.438 * row["Nodes score"] + 0.988 * (
        0.093 * row["Tumor_Size_new"]
        - 0.001 * row["Tumor_Size_new"] * row["Tumor_Size_new"]
        + 0.375 * row["Overall Grade"]
        + 0.017 * row["Age approximation"]
    )


data_cleaned = data_cleaned.copy()
data_cleaned["CTS5"] = data_cleaned.apply(get_CTS5_score, axis=1)

CTS5 = data_cleaned["CTS5"]


# We are now interested in the change of the number over the years.

# Creating a side by side list
list_with_year_avg_CTS5 = (
    data_cleaned.groupby("Year of diagnosis")["CTS5"].agg(["mean"]).sort_index()
)

# Extracting the years and the average survival months
years = list_with_year_avg_CTS5.index.astype(int)
average_CTS5_year = list_with_year_avg_CTS5["mean"]

# Plotting the average survival months by year
plt.figure(figsize=(12, 6))
plt.plot(years, average_CTS5_year)
plt.xlabel("Year of Diagnosis")
plt.ylabel("Average CTS5")
plt.show()


# We can now do a similar analysis for the CTS5 by age group.

# Creating a side by side list

# Step 1: Group by the age column and aggregate
list_with_age_avg_CTS5 = (
    data_cleaned.groupby("Age recode with <1 year olds")["CTS5"]
    .agg(["mean"])
    .reset_index()  # reset index so the age column is a normal column again
)

# Extract numeric ages again (e.g. 0 for "<1 year olds", 1 for "1-4 years", etc.)
ages_numeric = (
    list_with_age_avg_CTS5["Age recode with <1 year olds"]
    .str.extract(r"(\d+)")
    .astype(int)
    .squeeze()
)

average_CTS5_age = list_with_age_avg_CTS5["mean"]

plt.figure(figsize=(12, 6))
plt.plot(ages_numeric, average_CTS5_age)
plt.xlabel("Age Group")
plt.ylabel("Average CTS5")
plt.show()


# We want to create categories of years.
# We are interested in the average of CTS5 over these groups.

# Define the age groups
mask1 = data_cleaned["Year of diagnosis"].isin([1992, 1993, 1994, 1995, 1996])
mask2 = data_cleaned["Year of diagnosis"].isin([1997, 1998, 1999, 2000, 2001])
mask3 = data_cleaned["Year of diagnosis"].isin([2002, 2003, 2004, 2005, 2006])
mask4 = data_cleaned["Year of diagnosis"].isin([2007, 2008, 2009, 2010, 2011])
mask5 = data_cleaned["Year of diagnosis"].isin([2012, 2013, 2014, 2015, 2016])
mask6 = data_cleaned["Year of diagnosis"].isin([2017, 2018, 2019, 2020])


# Compute and print average CTS5 for each cohort
print("Average CTS5 for cohort 1992–1996:", data_cleaned[mask1]["CTS5"].mean())
print("Average CTS5 for cohort 1997–2001:", data_cleaned[mask2]["CTS5"].mean())
print("Average CTS5 for cohort 2002–2006:", data_cleaned[mask3]["CTS5"].mean())
print("Average CTS5 for cohort 2007–2011:", data_cleaned[mask4]["CTS5"].mean())
print("Average CTS5 for cohort 2012–2016:", data_cleaned[mask5]["CTS5"].mean())
print("Average CTS5 for cohort 2017–2020:", data_cleaned[mask6]["CTS5"].mean())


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
    data_cleaned[young_mask].groupby("Year of diagnosis")["CTS5"].mean().sort_index()
)
avg_number_middle = (
    data_cleaned[middle_aged_mask]
    .groupby("Year of diagnosis")["CTS5"]
    .mean()
    .sort_index()
)
avg_number_old = (
    data_cleaned[older_mask].groupby("Year of diagnosis")["CTS5"].mean().sort_index()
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
plt.ylabel("Average CTS5")
plt.title("Average CTS5 by Year and Age Group")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


print("Average CTS5 for younger group (30-44 years):")
print(avg_number_young.mean())
print("Average CTS5 for middle-aged group (45-69 years):")
print(avg_number_middle.mean())
print("Average CTS5 for older group (70+ years):")
print(avg_number_old.mean())


# We can be now assign each patient to one of 3 prognostic groups:
# CTS5 < 3.13 for low risk,
# CTS5 3.13 to 3.86 for intermediate risk
# CTS5 > 3.86 for high risk.


def get_prognostic_CTS5(row):
    CTS5_score = row["CTS5"]
    if CTS5_score < 3.13:
        return "Low Risk"
    elif 3.13 <= CTS5_score <= 3.86:
        return "Intermediate Risk"
    else:
        return "High Risk"


data_cleaned["Prognostic CTS5"] = data_cleaned.apply(get_prognostic_CTS5, axis=1)

prognostic = data_cleaned["Prognostic CTS5"]

# Plotting the distribution of prognostic CTS5
plt.figure()
plt.pie(prognostic.value_counts(), labels=prognostic.value_counts().index)
plt.title("Distribution of the Prognostic CTS5")
plt.show()


# We now want to see how these prognostic groups change over the years


# 1. Define 5‑year cohorts
data_cleaned["Cohort"] = pd.cut(
    data_cleaned["Year of diagnosis"],
    bins=[1991, 1996, 2001, 2006, 2011, 2016, 2021],
    labels=["1992–96", "1997–01", "2002–06", "2007–11", "2012–16", "2017–20"],
)

# 2. Group by Cohort + Prognostic CTS5 and pivot
cohort_counts = (
    data_cleaned.groupby(["Cohort", "Prognostic CTS5"]).size().unstack(fill_value=0)
)

# 3. Convert counts → proportions (each cohort sums to 1)
cohort_props = cohort_counts.div(cohort_counts.sum(axis=1), axis=0)

# 4. Plot the stacked bar chart
cohort_props.plot(
    kind="bar",
    stacked=True,
    figsize=(12, 6),
    color=["green", "orange", "blue"],  # match your palette
)

plt.xlabel("5-Year Cohort")
plt.ylabel("Proportion of Patients")
plt.title("Prognostic CTS5 Distribution by 5‑Year Cohort")
plt.legend(title="Prognostic Group")
plt.show()


# We are now interested in the survival analysis

# Create column with the survived years
data_cleaned["Survived years"] = pd.to_numeric(
    data_cleaned["Survival months"] / 12, errors="coerce"
)

prog_labels = ["Low Risk", "Intermediate Risk", "High Risk"]
max_months = 120
months = np.arange(0, max_months + 1)  # 0, 1, ..., 120
kmf = KaplanMeierFitter()

# 1) Crude step-curves, one plot per cohort
for cohort_label, df_cohort in data_cleaned.groupby("Cohort"):
    plt.figure(figsize=(6, 4))
    for prog in prog_labels:
        df_grp = df_cohort[df_cohort["Prognostic CTS5"] == prog]
        if df_grp.empty:
            continue
        surv_probs = [(df_grp["Survival months"] >= m).mean() for m in months]
        plt.step(months / 12, surv_probs, where="post", label=prog)

    # Mark 5‑ and 10‑year lines
    plt.axvline(5, color="gray", linestyle="--")
    plt.axvline(10, color="black", linestyle="--")

    # Limit to 0–10 years
    plt.xlim(0, 10)
    plt.ylim(0, 1)

    plt.xlabel("Years since diagnosis")
    plt.ylabel("Proportion alive")
    plt.title(f"Crude Survival (monthly) — Cohort {cohort_label}")
    plt.legend(title="CTS5")
    plt.tight_layout()
    plt.show()


# 2) Kaplan–Meier curves, one plot per cohort
for cohort_label, df_cohort in data_cleaned.groupby("Cohort"):
    plt.figure(figsize=(6, 4))
    for prog in prog_labels:
        df_grp = df_cohort[df_cohort["Prognostic CTS5"] == prog]
        if df_grp.empty:
            continue
        kmf.fit(
            durations=df_grp["Survived years"],
            event_observed=np.ones(len(df_grp)),
            label=prog,
        )
        kmf.plot_survival_function(ci_show=False)

    # Mark 5‑ and 10‑year lines
    plt.axvline(5, color="gray", linestyle="--")
    plt.axvline(10, color="black", linestyle="--")

    # Limit to 0–10 years
    plt.xlim(0, 10)
    plt.ylim(0, 1)

    plt.xlabel("Years since diagnosis")
    plt.ylabel("Survival probability")
    plt.title(f"Kaplan–Meier — Cohort {cohort_label}")
    plt.legend(title="CTS5")
    plt.tight_layout()
    plt.show()
