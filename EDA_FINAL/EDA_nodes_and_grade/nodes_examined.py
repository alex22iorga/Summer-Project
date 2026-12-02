import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()


# Create a new column based that shows the percentage of lymph nodes examined that were positive

# Group by year and count the number of positive lymph nodes
positive_counts = data_cleaned.groupby("Year of diagnosis")[
    "Regional nodes positive (1988+)"
].sum()

# Count total number of nodes examined by year
total_nodes = data_cleaned.groupby("Year of diagnosis")[
    "Regional nodes examined (1988+)"
].sum()

# Calculate percentage
positive_percentage = (positive_counts / total_nodes) * 100

# Plotting the distribution
plt.figure(figsize=(12, 6))
positive_percentage.plot(kind="bar")
plt.xlabel("Year of Diagnosis", fontsize=20)
plt.ylabel("Percentage of Positive Lymph Nodes (%)", fontsize=16)
plt.xticks(fontsize=11)
plt.yticks(fontsize=12)
# plt.title("Yearly Percentage of Positive Lymph Nodes Out of Total Examined Nodes")
plt.show()
