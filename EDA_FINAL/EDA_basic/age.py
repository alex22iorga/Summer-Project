import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()


# Extracting the age column
age = data_cleaned["AGE"]

# Check for inconsistent values - everything looks fine
print(age.unique())

# Number of records for each age group
age1 = age.value_counts().sort_index()
print(age1)

# Plotting the distribution of age values
plt.figure(figsize=(14, 6))
age1.plot(kind="bar")

# Make axis labels more visible
plt.xlabel("Age Groups", fontsize=20)
plt.ylabel("Number of Records", fontsize=20)

# Make tick labels more visible
plt.xticks(rotation=0, fontsize=12)
plt.yticks(fontsize=12)
# plt.title("Distribution of Age Values")
plt.show()
