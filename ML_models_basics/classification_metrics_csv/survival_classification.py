from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score
from sklearn.metrics import matthews_corrcoef


# Starting from this file, go up one level to ML_models_basics
base_folder = Path(__file__).resolve().parents[1]

# Build the path into csv_documents
csv_path = base_folder / "csv_documents" / "survival_classification_XGBoost.csv"

# Read the CSV
df = pd.read_csv(csv_path)

# Pull out the Series
y_valid = df["y_valid"]
preds = df["preds"]


# Calculate +- 2 years error
specific_number = 6

# First lets fix y_valid
df_specific = df[df["y_valid"] == specific_number]
df_specific_error = df_specific[
    (
        (df_specific["preds"] <= df_specific["y_valid"] + 2)
        & (df_specific["preds"] >= df_specific["y_valid"] - 2)
    )
]
error = df_specific_error.shape[0] / df_specific.shape[0]
print(
    "Probability that for y_valid =", specific_number, "we predict +- 2 years:", error
)

# Plotting the distribution
df_specific_plot = df_specific["preds"].value_counts().sort_index()
plt.figure(figsize=(14, 6))
df_specific_plot.plot(kind="bar")
plt.xlabel("Predicted survived years", fontsize=20)
plt.ylabel("Number of Records", fontsize=12)
plt.xticks(rotation=0, fontsize=10)
plt.yticks(fontsize=12)
# plt.title(
#    f"Distribution of the predicted survived years when the actual value is {specific_number}"
# )
plt.show()


# We can now fix preds
df_specific_new = df[df["preds"] == specific_number]
df_specific_error_new = df_specific_new[
    (
        (df_specific_new["y_valid"] <= df_specific_new["preds"] + 2)
        & (df_specific_new["y_valid"] >= df_specific_new["preds"] - 2)
    )
]
error_new = df_specific_error_new.shape[0] / df_specific_new.shape[0]
print(
    "Probability that for predicting =",
    specific_number,
    "the real number was +- 2 years:",
    error_new,
)

# Plotting the distribution
df_specific_new_plot = df_specific_new["y_valid"].value_counts().sort_index()
plt.figure(figsize=(14, 6))
df_specific_new_plot.plot(kind="bar")
plt.xlabel("Actual survived years", fontsize=20)
plt.ylabel("Number of Records", fontsize=10)
plt.xticks(rotation=0, fontsize=10)
plt.yticks(fontsize=12)
# plt.title(
#    f"Distribution of the actual survived years when we predicted {specific_number}"
# )
plt.show()


# Evaluate the model with accuracy score
accuracy_valid = accuracy_score(y_valid, preds)
print("accuracy:", accuracy_valid)


# Evaluare confusion matrix
cm = confusion_matrix(y_valid, preds)
# labels
labels = range(1, 32)

# Plot the confusion matrix
plt.figure(figsize=(16, 16))
alex = sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    annot_kws={"fontsize": 8},
    xticklabels=labels,
    yticklabels=labels,
)


# Access the colorbar
cbar = alex.collections[0].colorbar

# Change font of the colorbar label
cbar.set_label("Number of Incidents", fontsize=20)


plt.xlabel("Predicted", fontsize=20)
plt.ylabel("Actual", fontsize=20)
plt.xticks(fontsize=14)
plt.yticks(rotation=0, fontsize=14)
# plt.title("Confusion Matrix")
plt.show()


# Create bins for TN, TP, FN, and FP
# We will classify as 1 (positive) if survived less than or equal
# to 16 years, else 0 (negative)
y_valid_bin = (y_valid <= 16).astype(int)
preds_bin = (preds <= 16).astype(int)


# Evaluare confusion matrix - binned
cm_bin = confusion_matrix(y_valid_bin, preds_bin)
# labels
labels = ["More than 16 years", "16 years or less"]

# Plot the confusion matrix - binned
plt.figure(figsize=(5, 5))
alex2 = sns.heatmap(
    cm_bin, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels
)

# Access the colorbar
cbar = alex2.collections[0].colorbar

# Change font of the colorbar label
cbar.set_label("Number of Incidents", fontsize=11)

plt.xlabel("Predicted", fontsize=16)
plt.ylabel("Actual", fontsize=16)
plt.xticks(rotation=0, fontsize=10)
plt.yticks(rotation=0, fontsize=10)
# plt.title("Confusion Matrix")
plt.show()


# Define TN, TP, FN, and FP
# cm prints the following matrix:
# [[TN, FP],
# [FN, TP]]

TN = cm_bin[0, 0]  # y_valid > 16, preds > 16
FP = cm_bin[0, 1]  # y_valid > 16, preds <= 16
FN = cm_bin[1, 0]  # y_valid <= 16, preds > 16
TP = cm_bin[1, 1]  # y_valid <= 16, preds <= 16


print("y_valid <= 16, preds <= 16 (TP):", TP)
print("y_valid > 16, preds > 16 (TN):", TN)
print("y_valid <= 16, preds > 16 (FN):", FN)
print("y_valid > 16, preds <= 16 (FP):", FP)


# Plot binned confusion matrix as in textbook style
cm_bin_textbook = np.array([[TP, FN], [FP, TN]])
labels = ["16 years or less", "More than 16 years"]
plt.figure(figsize=(6, 5))
alex3 = sns.heatmap(
    cm_bin_textbook,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels,
)

# Access the colorbar
cbar = alex3.collections[0].colorbar

# Change font of the colorbar label
cbar.set_label("Number of Incidents", fontsize=11)

plt.xlabel("Predicted", fontsize=16)
plt.ylabel("Actual", fontsize=16)
plt.xticks(rotation=0, fontsize=10)
plt.yticks(rotation=0, fontsize=10)
plt.show()


# Evaluate the model with accuracy score
accuracy_bin = accuracy_score(y_valid_bin, preds_bin)
print("Accuracy:", accuracy_bin)


# Evaluate the model with classification accuracy
classification_accuracy = (TP + TN) / float(TP + TN + FP + FN)
print("Classification accuracy : {0:0.4f}".format(classification_accuracy))


# Evaluate the model with classification error
classification_error = (FP + FN) / float(TP + TN + FP + FN)
print("Classification error : {0:0.4f}".format(classification_error))


# Evaluate the model with precision score
precision = TP / float(TP + FP)
print("Precision : {0:0.4f}".format(precision))


# Evaluate the model with recall
recall = TP / float(TP + FN)
print("Recall or Sensitivity : {0:0.4f}".format(recall))


# Evaluate the model with true positive rate
true_positive_rate = TP / float(TP + FN)
print("True Positive Rate : {0:0.4f}".format(true_positive_rate))


# Evaluate the model with false positive rate
false_positive_rate = FP / float(FP + TN)
print("False Positive Rate : {0:0.4f}".format(false_positive_rate))


# Evaluate the model with specificity
specificity = TN / (TN + FP)
print("Specificity : {0:0.4f}".format(specificity))


#  Evaluate the model with F1 score
F1_score = 2 * TP / (2 * TP + FP + FN)
print("F1_score: {0:0.4f}".format(F1_score))


# Evaluate the model with ROC-AUC curve
fpr, tpr, thresholds = roc_curve(y_valid_bin, preds_bin)
plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, linewidth=2)
plt.plot([0, 1], [0, 1], "k--")
plt.rcParams["font.size"] = 12
plt.xlabel("False Positive Rate (1 - Specificity)")
plt.ylabel("True Positive Rate (Sensitivity)")
plt.show()


# Evaluate the model with ROC-AUC score
ROC_AUC = roc_auc_score(y_valid_bin, preds_bin)
print("ROC AUC : {:.4f}".format(ROC_AUC))


# Evaluate the model with MCC score
mcc = matthews_corrcoef(y_valid_bin, preds_bin)
print("MCC score:", mcc)


# We will now do the same just for the cases where both the actual and
# predicted survival are <= 16 years.
df_new = df[(df["y_valid"] <= 16) & (df["preds"] <= 16)]


# Pull out the Series
y_valid_new = df_new["y_valid"]
preds_new = df_new["preds"]


# Evaluate the model with accuracy score
accuracy_valid_new = accuracy_score(y_valid_new, preds_new)
print("accuracy:", accuracy_valid_new)


# Evaluare confusion matrix
cm_new = confusion_matrix(y_valid_new, preds_new, labels=range(1, 17))
# labels
labelsx = range(1, 17)
labelsy = range(1, 17)

# Plot the confusion matrix
plt.figure(figsize=(22, 22))
sns.heatmap(
    cm_new, annot=True, fmt="d", cmap="Blues", xticklabels=labelsx, yticklabels=labelsy
)
plt.xlabel("Predicted", fontsize=20)
plt.ylabel("Actual", fontsize=20)
plt.xticks(fontsize=14)
plt.yticks(rotation=0, fontsize=14)
# plt.title("Confusion Matrix")
plt.show()


# Create bins for TN, TP, FN, and FP
y_valid_bin_new = (y_valid_new <= 8).astype(int)
preds_bin_new = (preds_new <= 8).astype(int)


# Evaluare confusion matrix - binned
cm_bin_new = confusion_matrix(y_valid_bin_new, preds_bin_new)
# labels
labels_new = ["More than 8 years", "8 years or less"]

# Plot the confusion matrix - binned
plt.figure(figsize=(5, 5))
sns.heatmap(
    cm_bin_new,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels_new,
    yticklabels=labels_new,
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.yticks(rotation=0)
# plt.title("Confusion Matrix")
plt.show()


# Define TN, TP, FN, and FP
# cm prints the following matrix:
# [[TN, FP],
# [FN, TP]]

TN_new = cm_bin_new[0, 0]  # y_valid > 8, preds > 8
FP_new = cm_bin_new[0, 1]  # y_valid > 8, preds <= 8
FN_new = cm_bin_new[1, 0]  # y_valid <= 8, preds > 8
TP_new = cm_bin_new[1, 1]  # y_valid <= 8, preds <= 8

print("y_valid <= 8, preds <= 8 (TP):", TP_new)
print("y_valid > 8, preds > 8 (TN):", TN_new)
print("y_valid <= 8, preds > 8 (FN):", FN_new)
print("y_valid > 8, preds <= 8 (FP):", FP_new)


# Plot binned confusion matrix as in textbook style
cm_bin_textbook_new = np.array([[TP_new, FN_new], [FP_new, TN_new]])
labels_new = ["8 years or less", "More than 8 years"]
plt.figure(figsize=(6, 5))
alex4 = sns.heatmap(
    cm_bin_textbook_new,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels_new,
    yticklabels=labels_new,
)

# Access the colorbar
cbar = alex4.collections[0].colorbar

# Change font of the colorbar label
cbar.set_label("Number of Incidents", fontsize=11)

plt.xlabel("Predicted", fontsize=16)
plt.ylabel("Actual", fontsize=16)
plt.xticks(rotation=0, fontsize=10)
plt.yticks(rotation=0, fontsize=10)
plt.show()


# Evaluate the model with accuracy score
accuracy_bin_new = accuracy_score(y_valid_bin_new, preds_bin_new)
print("Accuracy:", accuracy_bin_new)


# Evaluate the model with classification accuracy
classification_accuracy_new = (TP_new + TN_new) / float(
    TP_new + TN_new + FP_new + FN_new
)
print("Classification accuracy : {0:0.4f}".format(classification_accuracy_new))


# Evaluate the model with classification error
classification_error_new = (FP_new + FN_new) / float(TP_new + TN_new + FP_new + FN_new)
print("Classification error : {0:0.4f}".format(classification_error_new))


# Evaluate the model with precision score
precision_new = TP_new / float(TP_new + FP_new)
print("Precision : {0:0.4f}".format(precision_new))


# Evaluate the model with recall
recall_new = TP_new / float(TP_new + FN_new)
print("Recall or Sensitivity : {0:0.4f}".format(recall_new))


# Evaluate the model with true positive rate
true_positive_rate_new = TP_new / float(TP_new + FN_new)
print("True Positive Rate : {0:0.4f}".format(true_positive_rate_new))


# Evaluate the model with false positive rate
false_positive_rate_new = FP_new / float(FP_new + TN_new)
print("False Positive Rate : {0:0.4f}".format(false_positive_rate_new))


# Evaluate the model with specificity
specificity_new = TN_new / (TN_new + FP_new)
print("Specificity : {0:0.4f}".format(specificity_new))


#  Evaluate the model with F1 score
F1_score_new = 2 * TP_new / (2 * TP_new + FP_new + FN_new)
print("F1_score: {0:0.4f}".format(F1_score_new))


# Evaluate the model with ROC-AUC curve
fpr_new, tpr_new, thresholds_new = roc_curve(y_valid_bin_new, preds_bin_new)
plt.figure(figsize=(8, 6))
plt.plot(fpr_new, tpr_new, linewidth=2)
plt.plot([0, 1], [0, 1], "k--")
plt.rcParams["font.size"] = 12
plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=20)
plt.ylabel("True Positive Rate (Sensitivity)", fontsize=20)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.show()


# Evaluate the model with ROC-AUC score
ROC_AUC_new = roc_auc_score(y_valid_bin_new, preds_bin_new)
print("ROC AUC : {:.4f}".format(ROC_AUC_new))


# Evaluate the model with MCC score
mcc_new = matthews_corrcoef(y_valid_bin_new, preds_bin_new)
print("MCC score:", mcc_new)
