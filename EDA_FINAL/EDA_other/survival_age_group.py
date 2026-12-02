import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()

# Select the age group
alex = "90+ "
data_cleaned = data_cleaned[data_cleaned["AGE"] == alex]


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


# Survival Analysis
survived_years = data_cleaned["Survival months"] / 12

# Create the cohorts
data_cleaned["Cohort"] = pd.cut(
    data_cleaned["Year of diagnosis"],
    bins=[1991, 2001, 2012],
    labels=["1992–01", "2002–11"],
)

# Create column with the survived years
data_cleaned["Survived years"] = data_cleaned["Survival months"] / 12


prog_labels = ["Excellent", "Good", "Moderate", "Poor"]
max_months = 120
months = np.arange(0, max_months + 1)  # 0, 1, ..., 120
kmf = KaplanMeierFitter()

# 1) Crude step-curves, one plot per cohort
for cohort_label, df_cohort in data_cleaned.groupby("Cohort"):
    plt.figure(figsize=(6, 4))
    for prog in prog_labels:
        df_grp = df_cohort[df_cohort["Prognostic NPI"] == prog]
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

    plt.xlabel("Years since diagnosis", fontsize=18)
    plt.ylabel("Proportion alive", fontsize=18)
    plt.legend(title="Prognostic NPI")
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.title(f"Crude : {cohort_label} : {alex} years", fontsize=18)
    # plt.title(f"Crude : {cohort_label}", fontsize=18)
    plt.tight_layout()
    plt.show()


# 2) Kaplan–Meier curves, one plot per cohort
for cohort_label, df_cohort in data_cleaned.groupby("Cohort"):
    plt.figure(figsize=(6, 4))
    for prog in prog_labels:
        df_grp = df_cohort[df_cohort["Prognostic NPI"] == prog]
        if df_grp.empty:
            continue
        y = df_grp["Survived years"]
        horizon = 10
        # Create durations in years (cap at horizon)
        durations_km = np.minimum(y, horizon)

        # CENSORING: Event observed only if death occurred before horizon
        event_km = (y < horizon).astype(int)

        kmf.fit(
            durations=durations_km,
            event_observed=event_km,
            label=prog,
        )
        kmf.plot_survival_function(ci_show=False)

    # Mark 5‑ and 10‑year lines
    plt.axvline(5, color="gray", linestyle="--")
    plt.axvline(10, color="black", linestyle="--")

    # Limit to 0–10 years
    plt.xlim(0, 10)
    plt.ylim(0, 1)

    plt.xlabel("Years since diagnosis", fontsize=18)
    plt.ylabel("Survival probability", fontsize=18)
    plt.legend(title="Prognostic NPI")
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.title(f"Kaplan–Meier : {cohort_label} : {alex} years", fontsize=18)
    # plt.title(f"Kaplan–Meier : {cohort_label}", fontsize=18)
    plt.tight_layout()
    plt.show()
