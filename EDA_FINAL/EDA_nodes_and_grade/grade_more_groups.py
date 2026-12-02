import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()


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


grade1 = data_cleaned1["Overall Grade"]
grade2 = data_cleaned2["Overall Grade"]
grade3 = data_cleaned3["Overall Grade"]
grade4 = data_cleaned4["Overall Grade"]
grade5 = data_cleaned5["Overall Grade"]
grade6 = data_cleaned6["Overall Grade"]
grade7 = data_cleaned7["Overall Grade"]
grade8 = data_cleaned8["Overall Grade"]
grade9 = data_cleaned9["Overall Grade"]
grade10 = data_cleaned10["Overall Grade"]
grade11 = data_cleaned11["Overall Grade"]
grade12 = data_cleaned12["Overall Grade"]

colors = ["red", "green", "blue"]
grade_order = [1, 2, 3]

# Get counts reindexed in the fixed order
counts1 = grade1.value_counts().reindex(grade_order, fill_value=0)
counts2 = grade2.value_counts().reindex(grade_order, fill_value=0)
counts3 = grade3.value_counts().reindex(grade_order, fill_value=0)
counts4 = grade4.value_counts().reindex(grade_order, fill_value=0)
counts5 = grade5.value_counts().reindex(grade_order, fill_value=0)
counts6 = grade6.value_counts().reindex(grade_order, fill_value=0)
counts7 = grade7.value_counts().reindex(grade_order, fill_value=0)
counts8 = grade8.value_counts().reindex(grade_order, fill_value=0)
counts9 = grade9.value_counts().reindex(grade_order, fill_value=0)
counts10 = grade10.value_counts().reindex(grade_order, fill_value=0)
counts11 = grade11.value_counts().reindex(grade_order, fill_value=0)
counts12 = grade12.value_counts().reindex(grade_order, fill_value=0)


# Plotting the distribution of grades
plt.figure()
plt.pie(counts1, labels=counts1.index, colors=colors)
plt.title("Distribution of Grade of Cancer for 30-34 years")
plt.show()


# Plotting the distribution of grades
plt.figure()
plt.pie(counts2, labels=counts2.index, colors=colors)
plt.title("Distribution of Grade of Cancer for 35-39 years")
plt.show()

# Plotting the distribution of grades
plt.figure()
plt.pie(counts3, labels=counts3.index, colors=colors)
plt.title("Distribution of Grade of Cancer for 40-44 years")
plt.show()

# Plotting the distribution of grades
plt.figure()
plt.pie(counts4, labels=counts4.index, colors=colors)
plt.title("Distribution of Grade of Cancer for 45-49 years")
plt.show()

# Plotting the distribution of grades
plt.figure()
plt.pie(counts5, labels=counts5.index, colors=colors)
plt.title("Distribution of Grade of Cancer for 50-54 years")
plt.show()

# Plotting the distribution of grades
plt.figure()
plt.pie(counts6, labels=counts6.index, colors=colors)
plt.title("Distribution of Grade of Cancer for 55-59 years")
plt.show()


# Plotting the distribution of grades
plt.figure()
plt.pie(counts7, labels=counts7.index, colors=colors)
plt.title("Distribution of Grade of Cancer for 60-64 years")
plt.show()


# Plotting the distribution of grades
plt.figure()
plt.pie(counts8, labels=counts8.index, colors=colors)
plt.title("Distribution of Grade of Cancer for 65-69 years")
plt.show()

# Plotting the distribution of grades
plt.figure()
plt.pie(counts9, labels=counts9.index, colors=colors)
plt.title("Distribution of Grade of Cancer for 70-74 years")
plt.show()


# Plotting the distribution of grades
plt.figure()
plt.pie(counts10, labels=counts10.index, colors=colors)
plt.title("Distribution of Grade of Cancer for 75-79 years")
plt.show()


# Plotting the distribution of grades
plt.figure()
plt.pie(counts11, labels=counts11.index, colors=colors)
plt.title("Distribution of Grade of Cancer for 80-84 years")
plt.show()

# Plotting the distribution of grades
plt.figure()
plt.pie(counts2, labels=counts12.index, colors=colors)
plt.title("Distribution of Grade of Cancer for 85+ years")
plt.show()
