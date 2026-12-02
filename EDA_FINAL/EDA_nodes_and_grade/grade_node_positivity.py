import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()


# Group by grade and count the number of positive lymph nodes
positive_counts = data_cleaned.groupby("Overall Grade")[
    "Regional nodes positive (1988+)"
].sum()

# Count total number of nodes examined by year
total_nodes = data_cleaned.groupby("Overall Grade")[
    "Regional nodes examined (1988+)"
].sum()

# Calculate percentage
positive_percentage = (positive_counts / total_nodes) * 100

# Plotting the distribution
plt.figure(figsize=(12, 6))
positive_percentage.plot(kind="bar")
plt.xlabel("Node Score")
plt.xticks(rotation=0)
plt.ylabel("Percentage of Positive Lymph Nodes (%)")
plt.title("Percentage of Positive Lymph Nodes Out of Total Examined Nodes")
plt.show()


# We can now check each age group


data_cleaned1 = data_cleaned[
    (data_cleaned["Age recode with <1 year olds"] == "30-34 years")
]
data_cleaned2 = data_cleaned[
    (data_cleaned["Age recode with <1 year olds"] == "35-39 years")
]
data_cleaned3 = data_cleaned[
    (data_cleaned["Age recode with <1 year olds"] == "40-44 years")
]
data_cleaned4 = data_cleaned[
    (data_cleaned["Age recode with <1 year olds"] == "45-49 years")
]
data_cleaned5 = data_cleaned[
    (data_cleaned["Age recode with <1 year olds"] == "50-54 years")
]
data_cleaned6 = data_cleaned[
    (data_cleaned["Age recode with <1 year olds"] == "55-59 years")
]
data_cleaned7 = data_cleaned[
    (data_cleaned["Age recode with <1 year olds"] == "60-64 years")
]
data_cleaned8 = data_cleaned[
    (data_cleaned["Age recode with <1 year olds"] == "65-69 years")
]
data_cleaned9 = data_cleaned[
    (data_cleaned["Age recode with <1 year olds"] == "70-74 years")
]
data_cleaned10 = data_cleaned[
    (data_cleaned["Age recode with <1 year olds"] == "75-79 years")
]
data_cleaned11 = data_cleaned[
    (data_cleaned["Age recode with <1 year olds"] == "80-84 years")
]
data_cleaned12 = data_cleaned[
    (data_cleaned["Age recode with <1 year olds"] == "85+ years")
]


# Calculate percentage
positive_percentage1 = (
    data_cleaned1.groupby("Overall Grade")["Regional nodes positive (1988+)"].sum()
    / data_cleaned1.groupby("Overall Grade")["Regional nodes examined (1988+)"].sum()
) * 100

# Plotting the distribution
plt.figure(figsize=(12, 6))
positive_percentage1.plot(kind="bar")
plt.xlabel("Node score (30-34 years)")
plt.xticks(rotation=0)
plt.ylabel("Percentage of Positive Lymph Nodes (%)")
plt.title("Percentage of Positive Lymph Nodes Out of Total Examined Nodes")
plt.show()


# Calculate percentage
positive_percentage2 = (
    data_cleaned2.groupby("Overall Grade")["Regional nodes positive (1988+)"].sum()
    / data_cleaned2.groupby("Overall Grade")["Regional nodes examined (1988+)"].sum()
) * 100

# Plotting the distribution
plt.figure(figsize=(12, 6))
positive_percentage2.plot(kind="bar")
plt.xlabel("Node score (35-39 years)")
plt.xticks(rotation=0)
plt.ylabel("Percentage of Positive Lymph Nodes (%)")
plt.title("Percentage of Positive Lymph Nodes Out of Total Examined Nodes")
plt.show()


# Calculate percentage
positive_percentage3 = (
    data_cleaned3.groupby("Overall Grade")["Regional nodes positive (1988+)"].sum()
    / data_cleaned3.groupby("Overall Grade")["Regional nodes examined (1988+)"].sum()
) * 100

# Plotting the distribution
plt.figure(figsize=(12, 6))
positive_percentage3.plot(kind="bar")
plt.xlabel("Node score (40-44 years)")
plt.xticks(rotation=0)
plt.ylabel("Percentage of Positive Lymph Nodes (%)")
plt.title("Percentage of Positive Lymph Nodes Out of Total Examined Nodes")
plt.show()


# Calculate percentage
positive_percentage4 = (
    data_cleaned4.groupby("Overall Grade")["Regional nodes positive (1988+)"].sum()
    / data_cleaned4.groupby("Overall Grade")["Regional nodes examined (1988+)"].sum()
) * 100

# Plotting the distribution
plt.figure(figsize=(12, 6))
positive_percentage4.plot(kind="bar")
plt.xlabel("Node score (45-49 years)")
plt.xticks(rotation=0)
plt.ylabel("Percentage of Positive Lymph Nodes (%)")
plt.title("Percentage of Positive Lymph Nodes Out of Total Examined Nodes")
plt.show()


# Calculate percentage
positive_percentage5 = (
    data_cleaned5.groupby("Overall Grade")["Regional nodes positive (1988+)"].sum()
    / data_cleaned5.groupby("Overall Grade")["Regional nodes examined (1988+)"].sum()
) * 100

# Plotting the distribution
plt.figure(figsize=(12, 6))
positive_percentage5.plot(kind="bar")
plt.xlabel("Node score (50-54 years)")
plt.xticks(rotation=0)
plt.ylabel("Percentage of Positive Lymph Nodes (%)")
plt.title("Percentage of Positive Lymph Nodes Out of Total Examined Nodes")
plt.show()


# Calculate percentage
positive_percentage6 = (
    data_cleaned6.groupby("Overall Grade")["Regional nodes positive (1988+)"].sum()
    / data_cleaned6.groupby("Overall Grade")["Regional nodes examined (1988+)"].sum()
) * 100

# Plotting the distribution
plt.figure(figsize=(12, 6))
positive_percentage6.plot(kind="bar")
plt.xlabel("Node score (55-59 years)")
plt.xticks(rotation=0)
plt.ylabel("Percentage of Positive Lymph Nodes (%)")
plt.title("Percentage of Positive Lymph Nodes Out of Total Examined Nodes")
plt.show()


# Calculate percentage
positive_percentage7 = (
    data_cleaned7.groupby("Overall Grade")["Regional nodes positive (1988+)"].sum()
    / data_cleaned7.groupby("Overall Grade")["Regional nodes examined (1988+)"].sum()
) * 100

# Plotting the distribution
plt.figure(figsize=(12, 6))
positive_percentage7.plot(kind="bar")
plt.xlabel("Node score (60-64 years)")
plt.xticks(rotation=0)
plt.ylabel("Percentage of Positive Lymph Nodes (%)")
plt.title("Percentage of Positive Lymph Nodes Out of Total Examined Nodes")
plt.show()


# Calculate percentage
positive_percentage8 = (
    data_cleaned8.groupby("Overall Grade")["Regional nodes positive (1988+)"].sum()
    / data_cleaned8.groupby("Overall Grade")["Regional nodes examined (1988+)"].sum()
) * 100

# Plotting the distribution
plt.figure(figsize=(12, 6))
positive_percentage8.plot(kind="bar")
plt.xlabel("Node score (65-69 years)")
plt.xticks(rotation=0)
plt.ylabel("Percentage of Positive Lymph Nodes (%)")
plt.title("Percentage of Positive Lymph Nodes Out of Total Examined Nodes")
plt.show()


# Calculate percentage
positive_percentage9 = (
    data_cleaned9.groupby("Overall Grade")["Regional nodes positive (1988+)"].sum()
    / data_cleaned9.groupby("Overall Grade")["Regional nodes examined (1988+)"].sum()
) * 100

# Plotting the distribution
plt.figure(figsize=(12, 6))
positive_percentage9.plot(kind="bar")
plt.xlabel("Node score (70-74 years)")
plt.xticks(rotation=0)
plt.ylabel("Percentage of Positive Lymph Nodes (%)")
plt.title("Percentage of Positive Lymph Nodes Out of Total Examined Nodes")
plt.show()


# Calculate percentage
positive_percentage10 = (
    data_cleaned10.groupby("Overall Grade")["Regional nodes positive (1988+)"].sum()
    / data_cleaned10.groupby("Overall Grade")["Regional nodes examined (1988+)"].sum()
) * 100

# Plotting the distribution
plt.figure(figsize=(12, 6))
positive_percentage10.plot(kind="bar")
plt.xlabel("Node score (75-79 years)")
plt.xticks(rotation=0)
plt.ylabel("Percentage of Positive Lymph Nodes (%)")
plt.title("Percentage of Positive Lymph Nodes Out of Total Examined Nodes")
plt.show()


# Calculate percentage
positive_percentage11 = (
    data_cleaned11.groupby("Overall Grade")["Regional nodes positive (1988+)"].sum()
    / data_cleaned11.groupby("Overall Grade")["Regional nodes examined (1988+)"].sum()
) * 100

# Plotting the distribution
plt.figure(figsize=(12, 6))
positive_percentage11.plot(kind="bar")
plt.xlabel("Node score (80-84 years)")
plt.xticks(rotation=0)
plt.ylabel("Percentage of Positive Lymph Nodes (%)")
plt.title("Percentage of Positive Lymph Nodes Out of Total Examined Nodes")
plt.show()


# Calculate percentage
positive_percentage12 = (
    data_cleaned12.groupby("Overall Grade")["Regional nodes positive (1988+)"].sum()
    / data_cleaned12.groupby("Overall Grade")["Regional nodes examined (1988+)"].sum()
) * 100

# Plotting the distribution
plt.figure(figsize=(12, 6))
positive_percentage12.plot(kind="bar")
plt.xlabel("Node score (85+ years)")
plt.xticks(rotation=0)
plt.ylabel("Percentage of Positive Lymph Nodes (%)")
plt.title("Percentage of Positive Lymph Nodes Out of Total Examined Nodes")
plt.show()
