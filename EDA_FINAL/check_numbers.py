import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()

# 1) Extracting the age column
print("Start with Age")
age = data_cleaned["AGE"]


# Masks
mask1_age = ["30-34 ","35-39 "]
mask2_age = ["40-44 ","45-49 ", "50-54 ","55-59 ", "60-64 ","65-69 ", "70-74 "]
mask3_age = ["75-79 ", "80-84 ", "85-89 ", "90+ "]

# Number of record in each mask
no1_age = age.isin(mask1_age).sum()
no2_age = age.isin(mask2_age).sum()
no3_age = age.isin(mask3_age).sum()

print(no1_age, no2_age, no3_age)



# 2) Tumour Size
print("Move to Tomour Size")
tumour_size = data_cleaned["SIZE(CM)"]

less_than_2 = 0
between_2_and_5 = 0
greater_than_5 = 0

for size in tumour_size:
    if size < 2:
        less_than_2 += 1
    elif 2 <= size <= 5:
        between_2_and_5 += 1
    else:  # size > 5
        greater_than_5 += 1

print(less_than_2, between_2_and_5, greater_than_5)


# 3) Grade
print("Move to Grade")
grade = data_cleaned["GRADE"]

# Number of records for each group
grade1 = grade.value_counts().sort_index()
print(grade1)

# 4) Node Positive People
print("Move to Node Positive People")
number_limph = data_cleaned["Regional nodes positive (1988+)"]
number_node_positive = 0
number_node_negative = 0
for number in number_limph:
    if number > 0:
        number_node_positive += 1
    else:
        number_node_negative +=1
print(number_node_positive, number_node_negative)

# 5) ER 
print("Move to ER")
er = data_cleaned["ER Status Recode Breast Cancer (1990+)"].value_counts().sort_index()
print(er)

# 6) PR 
print("Move to PR")
pr = data_cleaned["PR Status Recode Breast Cancer (1990+)"].value_counts().sort_index()
print(pr)

