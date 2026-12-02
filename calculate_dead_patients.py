import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from V11_data_cleaning import data_cleaned

data_cleaned = data_cleaned.copy()

# Size of the dataset
print("Size of the dataset:", data_cleaned.shape)

# Number of dead patients
dead_patients = data_cleaned[
    (data_cleaned["SEER cause-specific death classification"] == "Dead (attributable to this cancer dx)") |
    (data_cleaned["SEER other cause of death classification"] == "Dead (attributable to causes other than this cancer dx)")
]   

print("Number of dead patients:", dead_patients.shape)