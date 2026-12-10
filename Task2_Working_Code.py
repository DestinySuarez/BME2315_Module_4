#All the imports I need for this file
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

expression = pd.read_csv("train_expression_log2TPM.csv", index_col=0)
metadata = pd.read_csv("train_metadata.csv", index_col=0)
hallmarks = pd.read_csv("hallmark_genes_core.csv")

print("Expression:", expression.shape)
print("Metadata:", metadata.shape)
print("Metadata columns:", metadata.columns.tolist())

#Hallmark gene selection
hallmark_name = "Sustaining Proliferative Signaling"

genes = hallmarks[hallmark_name].dropna().astype(str).tolist()
genes = [gene for gene in genes if gene in expression.columns]

print("Hallmark genes found:", len(genes))

X = expression[genes].copy()

#Match samples and filter cancer types
common_samples = expression.index.intersection(metadata.index)

expression = expression.loc[common_samples]
metadata = metadata.loc[common_samples]

metadata = metadata[
    metadata["cancer_type"].isin(["COAD", "READ"])
].copy()

expression = expression.loc[metadata.index]

print("Cancer types:", metadata["cancer_type"].value_counts())
print("Samples after cancer filtering:", len(metadata))

#Identify stage column
print(metadata.columns.tolist())

# Convert cancer stages into Early and Late categories

def classify_stage(stage):
    if pd.isna(stage):
        return np.nan

    stage = str(stage).upper()

    if "STAGE I" in stage or "STAGE II" in stage:
        return "Early"
    elif "STAGE III" in stage or "STAGE IV" in stage:
        return "Late"

    return np.nan


metadata["stage_group"] = metadata["ajcc_pathologic_tumor_stage"].apply(classify_stage)

# Remove samples without valid stage labels
valid_samples = metadata["stage_group"].notna()

metadata = metadata.loc[valid_samples].copy()
X = expression.loc[metadata.index, genes].copy()

y = metadata["stage_group"].map({"Early": 0, "Late": 1})

print("Stage distribution:")
print(metadata["stage_group"].value_counts())

print("Features:", X.shape)
print("Labels:", y.shape)
