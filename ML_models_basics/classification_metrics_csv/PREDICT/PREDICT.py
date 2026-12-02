import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import roc_auc_score
from sklearn.metrics import matthews_corrcoef
import math
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from V11_ML_data import data_cleaned

data_cleaned = data_cleaned.copy()

# Filter the dataset
data_cleaned = (
    data_cleaned[data_cleaned["Year of diagnosis"] < 2018]  # keep patients with >=5 years in study
    .drop(columns=["Regional nodes examined (1988+)", "Chemotherapy Binary"])  # not used in PREDICT model
    .loc[lambda df: df["Surgery Binary"] == 1]  # PREDICT model only applies to surgery patients
)


# PREDICT model implementation
def benefits32(
    year_in=2017,
    age_start_in=50,
    size_in=20,
    grade_in=2,
    nodes_in=2,
    er_in=1,
    pr_in=1,
    radio_in=1,
):
    coeffs = pd.DataFrame(
        {
            "variable": [
                "ag1_er0",
                "ag2_er0",
                "sz1_er0",
                "nd1_er0",
                "gr1_er0",
                "sc1_er0",
                "yr1_er0",
                "ag1_er1",
                "ag2_er1",
                "sz1_er1",
                "nd1_er1",
                "gr1_er1",
                "sc1_er1",
                "yr1_er1",
                "ag_ot_ea.beta.1",
                "ag_ot_ea.beta.2",
                "yr_ot_ea.beta",
                "h0_br_i",
                "h0_br_t1",
                "h0_br_t2",
                "h1_br_i",
                "h1_br_t1",
                "h1_br_t2",
                "h_ot_i",
                "h_ot_t1",
                "h_ot_t2",
            ],
            "beta": [
                1.7560679383953317,
                4.555274634880487,
                0.7443277265210039,
                0.6308590364310884,
                0.3462287839000938,
                -0.2110969326598672,
                -0.045504610416172736,
                0.1958986203588129,
                2.929125051895787,
                2.27417420673498,
                0.6724828209061207,
                0.7050339629739382,
                -0.32039363353015476,
                -0.048251370712776756,
                4.211443507724736,
                -31.41202815365277,
                -0.021186462111818898,
                -3.0153139765165835,
                -0.5755380524044251,
                -0.1028439317178058,
                -2.3193510039281637,
                -3.622538332641392,
                -0.542240944493945,
                -4.845654758283992,
                1.341348310005262,
                0.49539394353046057,
            ],
        }
    )

    (
        ag1_er0,
        ag2_er0,
        sz1_er0,
        nd1_er0,
        gr1_er0,
        sc1_er0,
        yr1_er0,
        ag1_er1,
        ag2_er1,
        sz1_er1,
        nd1_er1,
        gr1_er1,
        sc1_er1,
        yr1_er1,
        ag_ot_ea_beta_1,
        ag_ot_ea_beta_2,
        yr_ot_ea_beta,
        h0_br_i,
        h0_br_t1,
        h0_br_t2,
        h1_br_i,
        h1_br_t1,
        h1_br_t2,
        h_ot_i,
        h_ot_t1,
        h_ot_t2,
    ) = coeffs["beta"].values

    year = year_in
    age_start = age_start_in
    size = size_in
    grade = grade_in
    nodes = nodes_in
    er = er_in
    pr = pr_in
    radio = radio_in

    grade = 2.13 if grade == 9 else grade

    time = np.arange(1, 16)
    age = age_start - 24

    age_mfp_1 = ((age / 100) ** -0.5) if er == 1 else (age / 100)
    age_beta_1 = ag1_er1 if er == 1 else ag1_er0
    age_mfp_2 = ((age / 100) ** 2) if er == 1 else (age / 100) * np.log(age / 100)
    age_beta_2 = ag2_er1 if er == 1 else ag2_er0
    size_mfp = (1 - np.exp(-size / 20)) if er == 1 else np.log(size)
    size_beta = sz1_er1 if er == 1 else sz1_er0
    nodes_mfp = np.log(nodes + 1)
    nodes_beta = nd1_er1 if er == 1 else nd1_er0
    grade_beta = gr1_er1 if er == 1 else gr1_er0
    year_br_beta = yr1_er1 if er == 1 else yr1_er0

    if pr == 1 and er == 1:
        pr_beta = -0.0619
    elif pr == 0 and er == 1:
        pr_beta = 0.2624
    elif pr == 1 and er == 0:
        pr_beta = -0.2231
    elif pr == 0 and er == 0:
        pr_beta = 0.0296
    else:
        pr_beta = 0

    r_breast = 0.82
    r_base_br = 0.55 if er == 0 else 0.7
    r_base_oth = -0.062
    c_oth = 0
    r_oth = 0

    mi = (
        ag_ot_ea_beta_1 * ((age / 100) ** 3)
        + ag_ot_ea_beta_2 * ((age / 100) ** 3 * np.log(age / 100))
        + yr_ot_ea_beta * (year - 2000)
        + r_base_oth
    )
    pi = (
        age_beta_1 * age_mfp_1
        + age_beta_2 * age_mfp_2
        + size_beta * size_mfp
        + nodes_beta * nodes_mfp
        + grade_beta * grade
        + year_br_beta * (year - 2000)
        + pr_beta
        + r_base_br
    )

    c = 0
    h = 0
    h10 = np.zeros(15)
    t = 0
    b = 0
    r = np.log(r_breast) if radio == 1 else 0

    # rx tibble equivalent
    rx = pd.DataFrame(
        {
            "s": np.zeros(15),
            "r": np.repeat(r, 15),
            "rh": np.repeat(r + h, 15),
            "rc": np.repeat(r + c, 15),
            "rt": np.repeat(r + t, 15),
            "rb": np.repeat(r + b, 15),
            "rhc": np.repeat(r + h + c, 15),
            "rht": np.repeat(r + h + t, 15),
            "rhb": np.repeat(r + h + b, 15),
            "rct": np.repeat(r + c + t, 15),
            "rcb": np.repeat(r + c + b, 15),
            "rtb": np.repeat(r + t + b, 15),
            "rhct": np.repeat(r + h + c + t, 15),
            "rhcb": np.repeat(r + h + c + b, 15),
            "rhtb": np.repeat(r + h + t + b, 15),
            "rctb": np.repeat(r + c + t + b, 15),
            "rhctb": np.repeat(r + h + c + t + b, 15),
            "h": np.repeat(h, 15),
            "hc": np.repeat(h + c, 15),
            "ht": np.repeat(h + t, 15),
            "hb": np.repeat(h + b, 15),
            "hct": np.repeat(h + c + t, 15),
            "hcb": np.repeat(h + c + b, 15),
            "htb": np.repeat(h + t + b, 15),
            "hctb": np.repeat(h + c + t + b, 15),
            "c": np.repeat(c, 15),
            "ct": np.repeat(c + t, 15),
            "cb": np.repeat(c + b, 15),
            "ctb": np.repeat(c + t + b, 15),
            "t": np.repeat(t, 15),
            "tb": np.repeat(t + b, 15),
            "rh10": r + h10,
            "rh10c": r + h10 + c,
            "rh10t": r + h10 + t,
            "rh10b": r + h10 + b,
            "rh10ct": r + h10 + c + t,
            "rh10cb": r + h10 + c + b,
            "rh10tb": r + h10 + t + b,
            "rh10ctb": r + h10 + c + t + b,
            "h10": h10,
            "h10c": h10 + c,
            "h10t": h10 + t,
            "h10b": h10 + b,
            "h10ct": h10 + c + t,
            "h10cb": h10 + c + b,
            "h10tb": h10 + t + b,
            "h10ctb": h10 + c + t + b,
        }
    )

    pi_rx = rx.add(pi, axis=0)
    mi_rx = rx.copy()
    for col in mi_rx.columns:
        if col == "s":
            mi_rx[col] = np.repeat(mi, 15)
        else:
            mi_rx[col] = mi + (
                0
                if col
                in ["h", "ht", "hb", "htb", "t", "tb", "h10", "h10t", "h10b", "h10tb"]
                else c_oth + (r_oth if "r" in col else 0)
            )

    base_m_cum_oth = np.exp(
        h_ot_i + h_ot_t1 * np.log(time / 10) + h_ot_t2 * (time / 10)
    )
    base_m_oth = np.copy(base_m_cum_oth)
    for i in range(1, 15):
        base_m_oth[i] = base_m_cum_oth[i] - base_m_cum_oth[i - 1]

    m_oth = base_m_oth[:, None] * np.exp(mi_rx.values)
    m_cum_oth = np.cumsum(m_oth, axis=0)
    s_cum_oth = np.exp(-m_cum_oth)
    m_cum_oth = 1 - s_cum_oth
    m_oth = np.copy(m_cum_oth)
    for j in range(m_oth.shape[1]):
        for i in range(1, 15):
            m_oth[i, j] = m_cum_oth[i, j] - m_cum_oth[i - 1, j]

    if er == 1:
        base_m_cum_br = np.exp(
            h1_br_i
            + h1_br_t1 * ((time / 10) ** -0.5)
            + h1_br_t2 * ((time / 10) ** -0.5 * np.log(time / 10))
        )
    else:
        base_m_cum_br = np.exp(
            h0_br_i
            + h0_br_t1 * ((time / 10) ** -1)
            + h0_br_t2 * ((time / 10) ** -1 * np.log(time / 10))
        )

    base_m_br = np.copy(base_m_cum_br)
    for i in range(1, 15):
        base_m_br[i] = base_m_cum_br[i] - base_m_cum_br[i - 1]

    m_br = base_m_br[:, None] * np.exp(pi_rx.values)
    m_cum_br = np.cumsum(m_br, axis=0)
    s_cum_br = np.exp(-m_cum_br)
    m_cum_br = 1 - s_cum_br
    m_br = np.copy(m_cum_br)
    for j in range(m_br.shape[1]):
        for i in range(1, 15):
            m_br[i, j] = m_cum_br[i, j] - m_cum_br[i - 1, j]

    m_cum_all = 1 - s_cum_oth * s_cum_br
    m_all = np.copy(m_cum_all)
    for j in range(m_all.shape[1]):
        for i in range(1, 15):
            m_all[i, j] = m_cum_all[i, j] - m_cum_all[i - 1, j]

    prop_br = m_br / (m_br + m_oth)
    pred_m_br = prop_br * m_all
    pred_cum_br = np.cumsum(pred_m_br, axis=0)
    pred_m_oth = m_all - pred_m_br
    pred_cum_oth = np.cumsum(pred_m_oth, axis=0)
    pred_cum_all = pred_cum_br + pred_cum_oth

    surv = pd.DataFrame(100 * (1 - pred_cum_all))

    return surv


# Regression
def get_predict_survival_regression(row):
    year = 2017
    age = row["Age approximation"]
    size = row["SIZE(CM)"] * 10
    grade = row["GRADE"]
    nodes = row["Regional nodes positive (1988+)"]
    er = row["ER Status Recode Breast Cancer (1990+) binary"]
    pr = row["PR Status Recode Breast Cancer (1990+) binary"]
    radiatherapy = row["Radiation Binary"]
    res = benefits32(year, age, size, grade, nodes, er, pr, radiatherapy)
    surv = res.iloc[:, 1].values / 100.0
    surv = np.insert(surv, 0, 1.0) # S(0)=1
    return np.trapezoid(surv, dx=1.0)



# Create the new columns
data_cleaned["PREDICT Survival Regression"] = data_cleaned.apply(get_predict_survival_regression, axis=1)
data_cleaned["PREDICT Survival Classifier"] = data_cleaned["PREDICT Survival Regression"].apply(lambda x: math.floor(x) + 1)


# keep diagnosis year available for evaluation filtering, but out of the modeling features
diagnosis_year = data_cleaned["Year of diagnosis"].copy()
data_cleaned = data_cleaned.drop(columns=["Year of diagnosis"])



# Select the prediction target
def get_groups_survival_months(row):
    return (row["Survival months"] // 12) + 1


data_cleaned["Survival months grouped"] = data_cleaned.apply(
    get_groups_survival_months, axis=1
)
data_cleaned = data_cleaned.drop(columns=["Survival months"])
y = data_cleaned["Survival months grouped"]


# Choosing features
X = data_cleaned.drop(columns=["Survival months grouped"])


# Divide data into training and validation subsets
X_train_full, X_valid_full, y_train, y_valid = train_test_split(
    X, y, train_size=0.8, test_size=0.2, random_state=0
)
diagnosis_year_valid = diagnosis_year.loc[X_valid_full.index]  # same split, same indices


# Select categorical columns
categorical_cols = [
    cname for cname in X_train_full.columns if X_train_full[cname].dtype == "object"
]

# Select numerical columns
numerical_cols = [
    cname
    for cname in X_train_full.columns
    if X_train_full[cname].dtype in ["int64", "float64"]
]


# Keep selected columns only
my_cols = categorical_cols + numerical_cols
X_train = X_train_full[my_cols].copy()
X_valid = X_valid_full[my_cols].copy()


# Training stays on everything; only the comparison gets windowed
eval_mask = diagnosis_year_valid >= 2008


# Select PREDICT survival column
predict_survival_regression_valid = X_valid.loc[eval_mask, "PREDICT Survival Regression"]
predict_survival_classifier_valid = X_valid.loc[eval_mask, "PREDICT Survival Classifier"]
y_valid_eval = y_valid.loc[eval_mask]


# Regression
# 1) Evaluate the model with MAE
MAE_score_predict1 = mean_absolute_error(y_valid_eval, predict_survival_regression_valid)
print("MAE predict:", MAE_score_predict1)

# 2) Evaluate the model with MSE
MSE_score_predict1 = mean_squared_error(y_valid_eval, predict_survival_regression_valid)
print("MSE predict:", MSE_score_predict1)

# 3) Evaluate the model with RMSE
RMSE_score_predict1 = np.sqrt(MSE_score_predict1)
print("RMSE predict:", RMSE_score_predict1)

# 4) Evaluate the model with r^2 score
R2_score_predict1 = r2_score(y_valid_eval, predict_survival_regression_valid)
print("R2 predict:", R2_score_predict1)


# Classification
# Create the 2x2 Matrix - Create bins for TN, TP, FN, and FP
# We will classify as 1 (positive) if survived less than or equal
# to 8 years, else 0 (negative)

# Bin at <= 8
y_valid_bin = (y_valid_eval <= 8).astype(int)
preds_bin   = (predict_survival_classifier_valid <= 8).astype(int)
cm_bin = confusion_matrix(y_valid_bin, preds_bin, labels=[0, 1])


# Define TN, TP, FN, and FP
# cm prints the following matrix:
# [[TN, FP],
# [FN, TP]]

TN = cm_bin[0, 0]  # y_valid > 8, preds > 8
FP = cm_bin[0, 1]  # y_valid > 8, preds <= 8
FN = cm_bin[1, 0]  # y_valid <= 8, preds > 8
TP = cm_bin[1, 1]  # y_valid <= 8, preds <= 8


# 1) Evaluate the model with accuracy score
accuracy_bin = accuracy_score(y_valid_bin, preds_bin)
print("Accuracy:", accuracy_bin)

# 2) Evaluate the model with classification accuracy
classification_accuracy = (TP + TN) / float(
    TP + TN + FP + FN
)
print("Classification accuracy : {0:0.4f}".format(classification_accuracy))

# 3) Evaluate the model with classification error
classification_error = (FP + FN) / float(TP + TN + FP + FN)
print("Classification error : {0:0.4f}".format(classification_error))

# 4) Evaluate the model with precision score
precision = TP / float(TP + FP)
print("Precision : {0:0.4f}".format(precision))

# 5) Evaluate the model with recall
recall = TP / float(TP + FN)
print("Recall or Sensitivity : {0:0.4f}".format(recall))

# 6) Evaluate the model with true positive rate
true_positive_rate = TP / float(TP + FN)
print("True Positive Rate : {0:0.4f}".format(true_positive_rate))

# 7) Evaluate the model with false positive rate
false_positive_rate = FP / float(FP + TN)
print("False Positive Rate : {0:0.4f}".format(false_positive_rate))

# 8) Evaluate the model with specificity
specificity = TN / (TN + FP)
print("Specificity : {0:0.4f}".format(specificity))

#  9) Evaluate the model with F1 score
F1_score = 2 * TP / (2 * TP + FP + FN)
print("F1_score: {0:0.4f}".format(F1_score))

# 10) Evaluate the model with ROC-AUC score
ROC_AUC = roc_auc_score(y_valid_bin, preds_bin)
print("ROC AUC : {:.4f}".format(ROC_AUC))

# 11) Evaluate the model with MCC score
mcc = matthews_corrcoef(y_valid_bin, preds_bin)
print("MCC score:", mcc)