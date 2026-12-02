import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()


# Keep only small tumors
tumor_size = data_cleaned["Tumor_Size"]
data_cleaned = data_cleaned[tumor_size < 15].copy()


# Create a new column based that shows the percentage of patients with positive lymph nodes

# Filter the rows with positive lymph nodes
positive_only = data_cleaned[data_cleaned["Regional nodes positive (1988+)"] > 0]

# Group by year and count the number of patients with positive lymph nodes
positive_counts = positive_only.groupby("Year of diagnosis").size()

# Count total patients by year
total_counts = data_cleaned.groupby("Year of diagnosis").size()

# Calculate percentage
positive_percentage = (positive_counts / total_counts) * 100

# Plotting the distribution
plt.figure(figsize=(12, 6))
positive_percentage.plot(kind="bar")
plt.xlabel("Year of Diagnosis")
plt.ylabel("Percentage of Patients with Positive Lymph Nodes (%)")
plt.title("Yearly Distribution of Patients with Positive Lymph Nodes")
plt.show()


# We now want to do something similar to the patients with high grade cancer.

# Filter the rows with high grade cancer
high_grade_only = data_cleaned[data_cleaned["Overall Grade"] > 2]

# Group by year and count the number of patients with high grade cancer
high_grade_counts = high_grade_only.groupby("Year of diagnosis").size()

# Calculate percentage
high_grade_percentage = (high_grade_counts / total_counts) * 100

# Plotting the distribution
plt.figure(figsize=(12, 6))
high_grade_percentage.plot(kind="bar")
plt.xlabel("Year of Diagnosis")
plt.ylabel("Percentage of Patients with High Grade Cancer (%)")
plt.title("Yearly Distribution of Patients with High Grade Cancer")
plt.show()
