import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()

# Extracting the type of cancer column
cancer_type = data_cleaned["ICD-O-3 Hist/behav, malignant"]

# Number of different cancer types
print(len(cancer_type.unique()))

# Top 20 most common cancer types
# print(cancer_type.value_counts().iloc[0:26])    # Group 1: 0–25
# print(cancer_type.value_counts().iloc[26:51])   # Group 2: 26–50
# print(cancer_type.value_counts().iloc[51:76])   # Group 3: 51–75
# print(cancer_type.value_counts().iloc[76:101])  # Group 4: 76–100
