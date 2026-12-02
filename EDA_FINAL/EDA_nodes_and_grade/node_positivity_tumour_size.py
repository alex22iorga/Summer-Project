import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()


# Create a new column based that shows the percentage of lymph nodes examined that were positive

# Group by year and count the number of positive lymph nodes
positive_counts = data_cleaned.groupby("SIZE(CM)")[
    "Regional nodes positive (1988+)"
].sum()

# Count total number of nodes examined by year
total_nodes = data_cleaned.groupby("SIZE(CM)")["Regional nodes examined (1988+)"].sum()

# Calculate percentage
positive_percentage = (positive_counts / total_nodes) * 100

# Plotting the distribution
plt.figure(figsize=(12, 6))
positive_percentage.plot(kind="bar")
plt.xlabel("Tumor size (mm)")
plt.xticks(rotation=0)
plt.ylabel("Percentage of Positive Lymph Nodes (%)")
plt.title("Percentage of Positive Lymph Nodes Out of Total Examined Nodes")
plt.show()


smoothed_values = gaussian_filter1d(positive_percentage.values, sigma=1.5)
plt.figure(figsize=(12, 6))
plt.plot(positive_percentage.index, smoothed_values, marker="o", color="darkgreen")
plt.xlabel("Tumor Size (mm)")
plt.ylabel("Smoothed Percentage of Positive Lymph Nodes (%)")
plt.title("Gaussian Smoothed Positive Lymph Node Percentage")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.show()
