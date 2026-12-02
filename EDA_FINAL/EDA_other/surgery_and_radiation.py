import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()

# Create NPI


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
        row["Overall Grade"] + row["Lymph Node Score"] + 0.02 * row["Tumor_Size"], 2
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

# Extracting the columns
surgery = data_cleaned["RX Summ--Surg Prim Site (1998+)"]
radiation = data_cleaned["RX Summ--Surg/Rad Seq"]

# Number of values
print(len(surgery.unique()))
print(len(radiation.unique()))

# Most common types
print(surgery.value_counts().head(10))
print(radiation.value_counts().head(8))


# Select relevant rows
data_cleaned1 = data_cleaned[
    (data_cleaned["RX Summ--Surg/Rad Seq"] == "Radiation after surgery")
]

data_cleaned2 = data_cleaned[
    (
        data_cleaned["RX Summ--Surg/Rad Seq"]
        == "No radiation and/or cancer-directed surgery"
    )
]

prognostic_rad = data_cleaned1["Prognostic NPI"]
prognostic_no = data_cleaned2["Prognostic NPI"]


print(len(prognostic_rad))
print(len(prognostic_no))

colors = ["red", "green", "blue", "yellow"]
grade_order = ["Good", "Moderate", "Poor", "Excellent"]

# Get counts reindexed in the fixed order
prognostic_rad = prognostic_rad.value_counts().reindex(grade_order, fill_value=0)
prognostic_no = prognostic_no.value_counts().reindex(grade_order, fill_value=0)

# Plotting the distribution of prognostic NPI
plt.figure()
plt.pie(prognostic_rad, labels=prognostic_rad.index)
plt.figtext(
    0.5,
    0.02,
    "Distribution of Prognostic NPI\n(Patients with Radiation Post-Surgery)",
    ha="center",
    fontsize=12,
)
plt.show()

plt.figure()
plt.pie(prognostic_no, labels=prognostic_no.index)
plt.figtext(
    0.5,
    0.02,
    "Distribution of Prognostic NPI\n(Patients with no radiation and/or cancer-directed surgery)",
    ha="center",
    fontsize=12,
)
plt.show()


lumpectomy = [
    "LUMPECTOMY",
    "PARTIAL MASTECTOMY",
    "SEGMENTAL MASTECTOMY",
    "PARTIAL MASTECTOMY WITH NIPPLE RESCTION",
    "PARTIAL MASTCETOMY WITH NIPPLE RESECTION",
    "REEXCISION",
]
mastectomy = [
    "MODIFIED RADICAL MASTECTOMY WITHOUT CONTRALATERAL BREAST",
    "SIMPLE MASTECOMY WITHOUT REMOVAL OF CONTRALATERAL BREAST",
    "MODIFIED RADICAL MASTECTOMY WITH RECONSTRUCTION",
    "SIMPLE MASTECTOMY WITH REMOVAL OF CONTRALATERAL BREAST",
    "MODIFIED RADICAL MASTECTOMY WITH REMOVAL OF CONTRALATERAL BREAST",
    "SUBCUTANEOUS MASTCETOMY",
    "MODIFIED RADICAL MASTECTOMY",
    "SIMPLE MASTECTOMY WITH IMPLANT RECONSTRUCTION",
    "SIMPLE MASTECTOMY AND IMPLANT RECONSTRUCTION",
    "SIMPLE MASTCETOMY",
    "SIMPLE MASTECTOMY WITH TISSUE RECONSTRUCTION",
    "SIMPLE MASTECTOMY AND TISSUE RECONSTRUCTION",
    "SIMPLE MASTECTOMY WITH RECONSTRUCTION",
    "SIMPLE MASTECTOMY AND RECONSTRUCTION",
    "SIMPLE MASTECTOMY WITH TISSUE AND IMPLANT RECONSTRUCTION",
    "RADICAL MASTECTOMY WITH RECONSTRUCTION",
    "MASTECTOMY NOS",
    "RADICAL MASTECTOMY WITHOUT CONTRALATERAL BREAST",
    "RADICAL MASTECTOMY WITH CONTRALATERAL BREAST",
    "RADICAL MASTECTOMY",
    "EXTENDED RADICAL MASTECTOMY WITHOUT CONTRALATERAL BREAST",
    "EXTENDED RADICAL MASTECTOMY",
]


data_cleaned_lumpectomy = data_cleaned[
    data_cleaned["RX Summ--Surg Prim Site (1998+)"].isin(lumpectomy)
]
data_cleaned_mastectomy = data_cleaned[
    data_cleaned["RX Summ--Surg Prim Site (1998+)"].isin(mastectomy)
]

prognostic_lumpectomy = data_cleaned_lumpectomy["Prognostic NPI"]
prognostic_mastectomy = data_cleaned_mastectomy["Prognostic NPI"]

print(len(prognostic_lumpectomy))
print(len(prognostic_mastectomy))

colors = ["red", "green", "blue", "yellow"]
grade_order = ["Good", "Moderate", "Poor", "Excellent"]

# Get counts reindexed in the fixed order
prognostic_lumpectomy = prognostic_lumpectomy.value_counts().reindex(
    grade_order, fill_value=0
)
prognostic_mastectomy = prognostic_mastectomy.value_counts().reindex(
    grade_order, fill_value=0
)

# Plotting the distribution of prognostic NPI
plt.figure()
plt.pie(
    prognostic_lumpectomy,
    labels=prognostic_lumpectomy.index,
)
plt.title("Distribution of the Prognostic NPI for lumpectomy")
plt.show()

# Plotting the distribution of prognostic NPI
plt.figure()
plt.pie(
    prognostic_mastectomy,
    labels=prognostic_mastectomy.index,
)
plt.title("Distribution of the Prognostic NPI for mastectomy")
plt.show()


data_cleaned1 = data_cleaned[
    data_cleaned["RX Summ--Surg Prim Site (1998+)"].isin(lumpectomy)
    & (data_cleaned["RX Summ--Surg/Rad Seq"] == "Radiation after surgery")
    & (data_cleaned["Chemotherapy recode (yes, no)"] == 1)
]

data_cleaned2 = data_cleaned[
    data_cleaned["RX Summ--Surg Prim Site (1998+)"].isin(lumpectomy)
    & (data_cleaned["RX Summ--Surg/Rad Seq"] == "Radiation after surgery")
    & (data_cleaned["Chemotherapy recode (yes, no)"] == 0)
]

data_cleaned3 = data_cleaned[
    data_cleaned["RX Summ--Surg Prim Site (1998+)"].isin(lumpectomy)
    & (
        data_cleaned["RX Summ--Surg/Rad Seq"]
        == "No radiation and/or cancer-directed surgery"
    )
    & (data_cleaned["Chemotherapy recode (yes, no)"] == 1)
]

data_cleaned4 = data_cleaned[
    data_cleaned["RX Summ--Surg Prim Site (1998+)"].isin(lumpectomy)
    & (
        data_cleaned["RX Summ--Surg/Rad Seq"]
        == "No radiation and/or cancer-directed surgery"
    )
    & (data_cleaned["Chemotherapy recode (yes, no)"] == 0)
]
data_cleaned5 = data_cleaned[
    data_cleaned["RX Summ--Surg Prim Site (1998+)"].isin(mastectomy)
    & (data_cleaned["RX Summ--Surg/Rad Seq"] == "Radiation after surgery")
    & (data_cleaned["Chemotherapy recode (yes, no)"] == 1)
]

data_cleaned6 = data_cleaned[
    data_cleaned["RX Summ--Surg Prim Site (1998+)"].isin(mastectomy)
    & (data_cleaned["RX Summ--Surg/Rad Seq"] == "Radiation after surgery")
    & (data_cleaned["Chemotherapy recode (yes, no)"] == 0)
]

data_cleaned7 = data_cleaned[
    data_cleaned["RX Summ--Surg Prim Site (1998+)"].isin(mastectomy)
    & (
        data_cleaned["RX Summ--Surg/Rad Seq"]
        == "No radiation and/or cancer-directed surgery"
    )
    & (data_cleaned["Chemotherapy recode (yes, no)"] == 1)
]

data_cleaned8 = data_cleaned[
    data_cleaned["RX Summ--Surg Prim Site (1998+)"].isin(mastectomy)
    & (
        data_cleaned["RX Summ--Surg/Rad Seq"]
        == "No radiation and/or cancer-directed surgery"
    )
    & (data_cleaned["Chemotherapy recode (yes, no)"] == 0)
]


prognostic1 = data_cleaned1["Prognostic NPI"]
prognostic2 = data_cleaned2["Prognostic NPI"]
prognostic3 = data_cleaned3["Prognostic NPI"]
prognostic4 = data_cleaned4["Prognostic NPI"]
prognostic5 = data_cleaned5["Prognostic NPI"]
prognostic6 = data_cleaned6["Prognostic NPI"]
prognostic7 = data_cleaned7["Prognostic NPI"]
prognostic8 = data_cleaned8["Prognostic NPI"]


print(len(prognostic1))
print(len(prognostic2))
print(len(prognostic3))
print(len(prognostic4))
print(len(prognostic5))
print(len(prognostic6))
print(len(prognostic7))
print(len(prognostic8))


colors = ["red", "green", "blue", "yellow"]

grade_order = ["Good", "Moderate", "Poor", "Excellent"]

# Get counts reindexed in the fixed order
prognostic1 = prognostic1.value_counts().reindex(grade_order, fill_value=0)
prognostic2 = prognostic2.value_counts().reindex(grade_order, fill_value=0)
prognostic3 = prognostic3.value_counts().reindex(grade_order, fill_value=0)
prognostic4 = prognostic4.value_counts().reindex(grade_order, fill_value=0)
prognostic5 = prognostic5.value_counts().reindex(grade_order, fill_value=0)
prognostic6 = prognostic6.value_counts().reindex(grade_order, fill_value=0)
prognostic7 = prognostic7.value_counts().reindex(grade_order, fill_value=0)
prognostic8 = prognostic8.value_counts().reindex(grade_order, fill_value=0)

# Plotting the distribution of prognostic NPI
plt.figure()
plt.pie(prognostic1, labels=prognostic1.index, colors=colors)

plt.title(
    "Distribution of the Prognostic NPI for lumpectomy (radiation after surgery, chemotherapy done)"
)
plt.show()


# Plotting the distribution of prognostic NPI
plt.figure()
plt.pie(prognostic2, labels=prognostic2.index, colors=colors)
plt.title(
    "Distribution of the Prognostic NPI for lumpectomy (radiation after surgery, no chemotherapy status)"
)
plt.show()


# Plotting the distribution of prognostic NPI
plt.figure()
plt.pie(prognostic3, labels=prognostic3.index, colors=colors)
plt.title(
    "Distribution of the Prognostic NPI for lumpectomy (no radiation after surgery, chemotherapy done)"
)
plt.show()


# Plotting the distribution of prognostic NPI
plt.figure()
plt.pie(prognostic4, labels=prognostic4.index, colors=colors)
plt.title(
    "Distribution of the Prognostic NPI for lumpectomy (no radiation after surgery, no chemotherapy status)"
)
plt.show()


# Plotting the distribution of prognostic NPI
plt.figure()
plt.pie(prognostic5, labels=prognostic5.index, colors=colors)
plt.title(
    "Distribution of the Prognostic NPI for mastectomy (radiation after surgery, chemotherapy done)"
)
plt.show()


# Plotting the distribution of prognostic NPI
plt.figure()
plt.pie(prognostic6, labels=prognostic6.index, colors=colors)
plt.title(
    "Distribution of the Prognostic NPI for mastectomy (radiation after surgery, no chemotherapy status)"
)
plt.show()


# Plotting the distribution of prognostic NPI
plt.figure()
plt.pie(prognostic7, labels=prognostic7.index, colors=colors)
plt.title(
    "Distribution of the Prognostic NPI for mastectomy (no radiation after surgery, chemotherapy done)"
)
plt.show()


# Plotting the distribution of prognostic NPI
plt.figure()
plt.pie(prognostic8, labels=prognostic8.index, colors=colors)
plt.title(
    "Distribution of the Prognostic NPI for mastectomy (no radiation after surgery, no chemotherapy status)"
)
plt.show()


data_cleaned_lumpectomy = data_cleaned[
    data_cleaned["RX Summ--Surg Prim Site (1998+)"].isin(lumpectomy)
]
data_cleaned_mastectomy = data_cleaned[
    data_cleaned["RX Summ--Surg Prim Site (1998+)"].isin(mastectomy)
]


# Survival Analysis for lumpectomy
survived_years = data_cleaned_lumpectomy["Survival months"] / 12

# Create the cohorts
data_cleaned_lumpectomy["Cohort"] = pd.cut(
    data_cleaned_lumpectomy["Year of diagnosis"],
    bins=[1991, 1996, 2001, 2006, 2011, 2016, 2021],
    labels=["1992–96", "1997–01", "2002–06", "2007–11", "2012–16", "2017–20"],
)

# Create column with the survived years
data_cleaned_lumpectomy["Survived years"] = (
    data_cleaned_lumpectomy["Survival months"] / 12
)


prog_labels = ["Excellent", "Good", "Moderate", "Poor"]
max_months = 120
months = np.arange(0, max_months + 1)  # 0, 1, ..., 120
kmf = KaplanMeierFitter()

# 1) Crude step-curves, one plot per cohort
for cohort_label, df_cohort in data_cleaned_lumpectomy.groupby("Cohort"):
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

    plt.xlabel("Years since diagnosis")
    plt.ylabel("Proportion alive")
    plt.title(f"Lumpectomy - Crude Survival (monthly) — Cohort {cohort_label}")
    plt.legend(title="Prognostic NPI")
    plt.tight_layout()
    plt.show()


# 2) Kaplan–Meier curves, one plot per cohort
for cohort_label, df_cohort in data_cleaned_lumpectomy.groupby("Cohort"):
    plt.figure(figsize=(6, 4))
    for prog in prog_labels:
        df_grp = df_cohort[df_cohort["Prognostic NPI"] == prog]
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
    plt.title(f"Lumpectomy - Kaplan–Meier — Cohort {cohort_label}")
    plt.legend(title="Prognostic NPI")
    plt.tight_layout()
    plt.show()


# Survival Analysis for mastecomy
survived_years = data_cleaned_mastectomy["Survival months"] / 12

# Create the cohorts
data_cleaned_mastectomy["Cohort"] = pd.cut(
    data_cleaned_mastectomy["Year of diagnosis"],
    bins=[1991, 1996, 2001, 2006, 2011, 2016, 2021],
    labels=["1992–96", "1997–01", "2002–06", "2007–11", "2012–16", "2017–20"],
)

# Create column with the survived years
data_cleaned_mastectomy["Survived years"] = (
    data_cleaned_mastectomy["Survival months"] / 12
)


prog_labels = ["Excellent", "Good", "Moderate", "Poor"]
max_months = 120
months = np.arange(0, max_months + 1)  # 0, 1, ..., 120
kmf = KaplanMeierFitter()

# 1) Crude step-curves, one plot per cohort
for cohort_label, df_cohort in data_cleaned_mastectomy.groupby("Cohort"):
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

    plt.xlabel("Years since diagnosis")
    plt.ylabel("Proportion alive")
    plt.title(f" Mastectomy - Crude Survival (monthly) — Cohort {cohort_label}")
    plt.legend(title="Prognostic NPI")
    plt.tight_layout()
    plt.show()


# 2) Kaplan–Meier curves, one plot per cohort
for cohort_label, df_cohort in data_cleaned_mastectomy.groupby("Cohort"):
    plt.figure(figsize=(6, 4))
    for prog in prog_labels:
        df_grp = df_cohort[df_cohort["Prognostic NPI"] == prog]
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
    plt.title(f"Mastectomy - Kaplan–Meier — Cohort {cohort_label}")
    plt.legend(title="Prognostic NPI")
    plt.tight_layout()
    plt.show()
