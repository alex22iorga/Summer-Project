import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()

# Extracting the 'Year of diagnosis' column
year_counts = data_cleaned["Year of diagnosis"].value_counts().sort_index()

# Plotting the distribution of records by year
plt.figure()
plt.pie(year_counts, labels=year_counts.index, textprops={"fontsize": 6})
plt.show()
