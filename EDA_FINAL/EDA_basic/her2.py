import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()

data_cleaned = data_cleaned[data_cleaned["Year of diagnosis"] > 2009]

her_2 = data_cleaned["Derived HER2 Recode (2010+)"]

print(her_2.unique())

her_21 = her_2.value_counts().sort_index()

print((data_cleaned["Derived HER2 Recode (2010+)"] == "Recode not available").sum())

data_cleaned = data_cleaned[
    data_cleaned["Derived HER2 Recode (2010+)"] != "Recode not available"
]

her_2 = data_cleaned["Derived HER2 Recode (2010+)"]

print(her_2.unique())

her_21 = her_2.value_counts().sort_index()

# Plotting the distribution of records
plt.figure()
plt.pie(her_21, labels=her_21.index)
plt.title("HER2 Recorde")
plt.show()
