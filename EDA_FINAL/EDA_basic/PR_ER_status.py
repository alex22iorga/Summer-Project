import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()

print(data_cleaned.shape[0])

data_cleaned = data_cleaned[
    data_cleaned["PR Status Recode Breast Cancer (1990+)"] != "Recode not available"
]

pr = data_cleaned["PR Status Recode Breast Cancer (1990+)"].value_counts().sort_index()
er = data_cleaned["ER Status Recode Breast Cancer (1990+)"].value_counts().sort_index()

print(data_cleaned.shape[0])

# Plotting the distribution of records by year
plt.figure()
plt.pie(pr, labels=pr.index)
plt.title("Distribution of PR Status")
plt.show()


# Plotting the distribution of records by year
plt.figure()
plt.pie(er, labels=er.index)
plt.title("Distribution of ER Status")
plt.show()
