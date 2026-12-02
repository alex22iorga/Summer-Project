import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter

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

prognostic = data_cleaned["Prognostic NPI"]


# We now check how many people did chemo in each year
# Filter the rows with positive chemo
positive_only = data_cleaned[data_cleaned["Chemotherapy Binary"] == "Yes"]

# Group by year and count the number of patients who did chemo
positive_counts = positive_only.groupby("Year of diagnosis").size()

# Count total patients by year
total_counts = data_cleaned.groupby("Year of diagnosis").size()

# Calculate percentage
positive_percentage = (positive_counts / total_counts) * 100

# Plotting the distribution
plt.figure(figsize=(12, 6))
positive_percentage.plot(kind="bar")
plt.xlabel("Year of Diagnosis", fontsize=18)
plt.ylabel("Percentage of Patients undergoing Chemotherapy", fontsize=14)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.show()


# We can now group people by the prognostic groups and check how many did chemo in each group
# We can then see how the susvival analysis looks for the ones that did and did not chemo in each group

# Counting how many patients did chemo in each prognostic group
chemo_counts = (
    data_cleaned.groupby(["Prognostic NPI", "Chemotherapy Binary"])
    .size()
    .unstack(fill_value=0)
)

print(chemo_counts)

# Plot it
chemo_counts.plot(kind="bar", stacked=True, figsize=(8, 5))
plt.xlabel("Prognostic NPI", fontsize=18)
plt.ylabel("Number of patients", fontsize=18)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.show()


# We are now interested in survival analysis
data_cleaned["Survived years"] = pd.to_numeric(
    data_cleaned["Survival months"] / 12, errors="coerce"
)

prog_labels = ["Excellent", "Good", "Moderate", "Poor"]
chemo_statuses = ["Yes", "No"]
max_months = 120
months = np.arange(0, max_months + 1)  # 0,1,…,120 months
kmf = KaplanMeierFitter()


# 1) Crude step‑curves (4 plots, one per prognostic group)
for prog in prog_labels:
    plt.figure(figsize=(8, 5))
    for chemo in chemo_statuses:
        df_grp = data_cleaned[
            (data_cleaned["Prognostic NPI"] == prog)
            & (data_cleaned["Chemotherapy Binary"] == chemo)
        ]
        if df_grp.empty:
            continue

        # proportion alive at each month
        surv_probs = [(df_grp["Survival months"] >= m).mean() for m in months]
        plt.step(months / 12, surv_probs, where="post", label=f"Chemo = {chemo}")

    # Mark 5‑ and 10‑year lines
    plt.axvline(5, color="gray", linestyle="--")
    plt.axvline(10, color="black", linestyle="--")

    # Limit to 0–10 years
    plt.xlim(0, 10)
    plt.ylim(0, 1)

    plt.xlabel("Years since diagnosis")
    plt.ylabel("Proportion alive")
    plt.title(f"Crude Survival — {prog}")
    plt.legend(title="Chemotherapy")
    plt.tight_layout()
    plt.show()


# 2) Kaplan–Meier curves (4 plots, one per prognostic group)
for prog in prog_labels:
    plt.figure(figsize=(8, 5))
    for chemo in chemo_statuses:
        df_grp = data_cleaned[
            (data_cleaned["Prognostic NPI"] == prog)
            & (data_cleaned["Chemotherapy Binary"] == chemo)
        ]
        if df_grp.empty:
            continue

        y = df_grp["Survived years"]
        horizon = 10
        # Create durations in years (cap at horizon)
        durations_km = np.minimum(y, horizon)

        # CENSORING: Event observed only if death occurred before horizon
        event_km = (y < horizon).astype(int)
        kmf.fit(
            durations=df_grp["Survived years"],
            event_observed=np.ones(
                len(df_grp)
            ),  # replace with df_grp["Event"] if you add censoring
            label=f"Chemo = {chemo}",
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
    plt.title(f"Kaplan–Meier Survival — {prog}")
    plt.legend(title="Chemotherapy")
    plt.tight_layout()
    plt.show()


# We can now group people by the prognostic groups and check how many did chemo in each group

# Create 5-years cohorts
data_cleaned1 = data_cleaned[data_cleaned["Year of diagnosis"].between(1992, 1996)]

data_cleaned2 = data_cleaned[data_cleaned["Year of diagnosis"].between(1997, 2001)]

data_cleaned3 = data_cleaned[data_cleaned["Year of diagnosis"].between(2002, 2006)]

data_cleaned4 = data_cleaned[data_cleaned["Year of diagnosis"].between(2007, 2011)]

data_cleaned5 = data_cleaned[data_cleaned["Year of diagnosis"].between(2012, 2016)]

data_cleaned6 = data_cleaned[data_cleaned["Year of diagnosis"].between(2017, 2022)]


# Counting how many patients did chemo in each prognostic group
chemo_counts1 = (
    data_cleaned1.groupby(["Prognostic NPI", "Chemotherapy Binary"])
    .size()
    .unstack(fill_value=0)
)

chemo_counts2 = (
    data_cleaned2.groupby(["Prognostic NPI", "Chemotherapy Binary"])
    .size()
    .unstack(fill_value=0)
)

chemo_counts3 = (
    data_cleaned3.groupby(["Prognostic NPI", "Chemotherapy Binary"])
    .size()
    .unstack(fill_value=0)
)

chemo_counts4 = (
    data_cleaned4.groupby(["Prognostic NPI", "Chemotherapy Binary"])
    .size()
    .unstack(fill_value=0)
)


chemo_counts5 = (
    data_cleaned5.groupby(["Prognostic NPI", "Chemotherapy Binary"])
    .size()
    .unstack(fill_value=0)
)

chemo_counts6 = (
    data_cleaned6.groupby(["Prognostic NPI", "Chemotherapy Binary"])
    .size()
    .unstack(fill_value=0)
)

# 3. Convert counts → proportions (each cohort sums to 1)
cohort_props1 = chemo_counts1.div(chemo_counts1.sum(axis=1), axis=0)
cohort_props2 = chemo_counts2.div(chemo_counts2.sum(axis=1), axis=0)
cohort_props3 = chemo_counts3.div(chemo_counts3.sum(axis=1), axis=0)
cohort_props4 = chemo_counts4.div(chemo_counts4.sum(axis=1), axis=0)
cohort_props5 = chemo_counts5.div(chemo_counts5.sum(axis=1), axis=0)
cohort_props6 = chemo_counts6.div(chemo_counts6.sum(axis=1), axis=0)


# Plot it
cohort_props1.plot(kind="bar", stacked=True, figsize=(8, 5))
plt.ylabel("Number of patients")
plt.title("Chemotherapy status by Prognostic NPI group in 1992-1996")
plt.show()

# Plot it
cohort_props2.plot(kind="bar", stacked=True, figsize=(8, 5))
plt.ylabel("Number of patients")
plt.title("Chemotherapy status by Prognostic NPI group in 1997-2001")
plt.show()

# Plot it
cohort_props3.plot(kind="bar", stacked=True, figsize=(8, 5))
plt.ylabel("Number of patients")
plt.title("Chemotherapy status by Prognostic NPI group in 2002-2006")
plt.show()

# Plot it
cohort_props4.plot(kind="bar", stacked=True, figsize=(8, 5))
plt.ylabel("Number of patients")
plt.title("Chemotherapy status by Prognostic NPI group in 2007-2011")
plt.show()

# Plot it
cohort_props5.plot(kind="bar", stacked=True, figsize=(8, 5))
plt.ylabel("Number of patients")
plt.title("Chemotherapy status by Prognostic NPI group in 2012-2016")
plt.show()

# Plot it
cohort_props6.plot(kind="bar", stacked=True, figsize=(8, 5))
plt.ylabel("Number of patients")
plt.title("Chemotherapy status by Prognostic NPI group in 2017-2022")
plt.show()
