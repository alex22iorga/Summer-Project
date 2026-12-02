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


# We are now interested in the change of the number over the years.

# Creating a side by side list
list_with_year_avg_NPI = (
    data_cleaned.groupby("Year of diagnosis")["NPI"].agg(["mean"]).sort_index()
)

# Extracting the years and the average survival months
years = list_with_year_avg_NPI.index.astype(int)
average_NPI_year = list_with_year_avg_NPI["mean"]

# Plotting the average survival months by year
plt.figure(figsize=(12, 6))
plt.plot(years, average_NPI_year)
plt.xlabel("Year of Diagnosis")
plt.ylabel("Average NPI")
plt.show()


# We can now do a similar analysis for the NPI by age group.

# Creating a side by side list

# Step 1: Group by the age column and aggregate
list_with_age_avg_NPI = (
    data_cleaned.groupby("AGE")["NPI"]
    .agg(["mean"])
    .reset_index()  # reset index so the age column is a normal column again
)

# Extract numeric ages again (e.g. 0 for "<1 year olds", 1 for "1-4 years", etc.)
ages_numeric = list_with_age_avg_NPI["AGE"].str.extract(r"(\d+)").astype(int).squeeze()

average_NPI_age = list_with_age_avg_NPI["mean"]

plt.figure(figsize=(12, 6))
plt.plot(ages_numeric, average_NPI_age)
plt.xlabel("Age Group")
plt.ylabel("Average NPI")
plt.show()


# We want to create categories of years.
# We are interested in the average of NPI over these groups.

# Define the age groups
mask1 = data_cleaned["Year of diagnosis"].isin([1992, 1993, 1994, 1995, 1996])
mask2 = data_cleaned["Year of diagnosis"].isin([1997, 1998, 1999, 2000, 2001])
mask3 = data_cleaned["Year of diagnosis"].isin([2002, 2003, 2004, 2005, 2006])
mask4 = data_cleaned["Year of diagnosis"].isin([2007, 2008, 2009, 2010, 2011])
mask5 = data_cleaned["Year of diagnosis"].isin([2012, 2013, 2014, 2015, 2016])
mask6 = data_cleaned["Year of diagnosis"].isin([2017, 2018, 2019, 2020, 2021, 2022])


# Compute and print average NPI for each cohort
print("Average NPI for cohort 1992–1996:", data_cleaned[mask1]["NPI"].mean())
print("Average NPI for cohort 1997–2001:", data_cleaned[mask2]["NPI"].mean())
print("Average NPI for cohort 2002–2006:", data_cleaned[mask3]["NPI"].mean())
print("Average NPI for cohort 2007–2011:", data_cleaned[mask4]["NPI"].mean())
print("Average NPI for cohort 2012–2016:", data_cleaned[mask5]["NPI"].mean())
print("Average NPI for cohort 2017–2022:", data_cleaned[mask6]["NPI"].mean())


# We want to create 3 categories of age groups.
# We are interested in the change of the number over the years in the 3 age groups.

# Define the age groups
young_mask = data_cleaned["AGE"].isin(["30-34 ", "35-39 ", "40-44 "])
middle_aged_mask = data_cleaned["AGE"].isin(["45-49 ", "50-59 ", "60-64 ", "65-69 "])
older_mask = data_cleaned["AGE"].isin(["70-74 ", "75-79 ", "80-84 ", "85-89 90+ "])

# Extracting the years for each age group
year1 = data_cleaned[young_mask]["Year of diagnosis"]
year2 = data_cleaned[middle_aged_mask]["Year of diagnosis"]
year3 = data_cleaned[older_mask]["Year of diagnosis"]

# Group and mean tumor size for each group
avg_number_young = (
    data_cleaned[young_mask].groupby("Year of diagnosis")["NPI"].mean().sort_index()
)
avg_number_middle = (
    data_cleaned[middle_aged_mask]
    .groupby("Year of diagnosis")["NPI"]
    .mean()
    .sort_index()
)
avg_number_old = (
    data_cleaned[older_mask].groupby("Year of diagnosis")["NPI"].mean().sort_index()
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
plt.ylabel("Average NPI")
plt.title("Average NPI by Year and Age Group")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


print("Average NPI for younger group (30-44 years):")
print(avg_number_young.mean())
print("Average NPI for middle-aged group (45-69 years):")
print(avg_number_middle.mean())
print("Average NPI for older group (70+ years):")
print(avg_number_old.mean())


# Plotting the distribution of prognostic NPI
plt.figure()
plt.pie(prognostic.value_counts(), labels=prognostic.value_counts().index)
# plt.title("Distribution of the Prognostic NPI")
plt.show()


# We now want to see how these prognostic groups change over the years


# 1. Define 5‑year cohorts
data_cleaned["Cohort"] = pd.cut(
    data_cleaned["Year of diagnosis"],
    bins=[1991, 1996, 2001, 2006, 2011, 2016, 2023],
    labels=["1992–96", "1997–01", "2002–06", "2007–11", "2012–16", "2017–22"],
)

# 2. Group by Cohort + Prognostic NPI and pivot
cohort_counts = (
    data_cleaned.groupby(["Cohort", "Prognostic NPI"]).size().unstack(fill_value=0)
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

plt.xlabel("5‑Year Cohort", fontsize=20)
plt.ylabel("Proportion of Patients", fontsize=20)
# plt.title("Prognostic NPI Distribution by 5‑Year Cohort")
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

plt.legend(
    title="Prognostic Group",
    loc="lower center",  # put inside the plot at bottom
    bbox_to_anchor=(0.5, -0.4),  # center it horizontally
    ncol=4,  # put labels in a single row like Excel
    frameon=True,  # Excel-style legend box
    framealpha=1,  # solid white background
    facecolor="white",  # Excel legend background
    edgecolor="black",  # thin border like Excel
)

plt.show()


# Survival Analysis
survived_years = data_cleaned["Survival months"] / 12

# Create the cohorts
data_cleaned["Cohort"] = pd.cut(
    data_cleaned["Year of diagnosis"],
    bins=[1991, 1996, 2001, 2006, 2011, 2016, 2023],
    labels=["1992–96", "1997–01", "2002–06", "2007–11", "2012–16", "2017–22"],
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
    plt.tight_layout()
    plt.show()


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

# Group and mean NPI for each group
avg_size1 = data_cleaned[mask1].groupby("Year of diagnosis")["NPI"].mean().sort_index()
avg_size2 = data_cleaned[mask2].groupby("Year of diagnosis")["NPI"].mean().sort_index()
avg_size3 = data_cleaned[mask3].groupby("Year of diagnosis")["NPI"].mean().sort_index()
avg_size4 = data_cleaned[mask4].groupby("Year of diagnosis")["NPI"].mean().sort_index()
avg_size5 = data_cleaned[mask5].groupby("Year of diagnosis")["NPI"].mean().sort_index()
avg_size6 = data_cleaned[mask6].groupby("Year of diagnosis")["NPI"].mean().sort_index()
avg_size7 = data_cleaned[mask7].groupby("Year of diagnosis")["NPI"].mean().sort_index()
avg_size8 = data_cleaned[mask8].groupby("Year of diagnosis")["NPI"].mean().sort_index()
avg_size9 = data_cleaned[mask9].groupby("Year of diagnosis")["NPI"].mean().sort_index()
avg_size10 = (
    data_cleaned[mask10].groupby("Year of diagnosis")["NPI"].mean().sort_index()
)
avg_size11 = (
    data_cleaned[mask11].groupby("Year of diagnosis")["NPI"].mean().sort_index()
)
avg_size12 = (
    data_cleaned[mask12].groupby("Year of diagnosis")["NPI"].mean().sort_index()
)
avg_size13 = (
    data_cleaned[mask13].groupby("Year of diagnosis")["NPI"].mean().sort_index()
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
plt.ylabel("Average NPI Score", fontsize=20)
# plt.title("Average NPI Score by Year and Age Group")
plt.legend()
plt.grid(True)
plt.xlim(1992, 2026)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.tight_layout()
plt.show()
