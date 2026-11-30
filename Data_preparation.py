# MEMBER 1 - DATA PREPARATION
# Pipeline : Raw dataset -> Data cleaning -> Target creation -> Clean dataset

# %% [1.1 Install Packages]
!pip install -q lightgbm xgboost optuna imbalanced-learn ucimlrepo

# %% [1.2 Import libraries]
import json
import time
import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from IPython.display import display

from ucimlrepo import fetch_ucirepo

import optuna

from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, roc_auc_score, average_precision_score,
    brier_score_loss, confusion_matrix, classification_report, roc_curve,
    precision_recall_curve, PrecisionRecallDisplay, ConfusionMatrixDisplay
)

from tqdm.auto import tqdm

# used by the calibration (Section 13) and website export (Section 15)
import sys
import shutil
import joblib
import importlib
from pathlib import Path
from importlib.metadata import version
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

from imblearn.ensemble import BalancedRandomForestClassifier, RUSBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", message="X does not have valid feature names", category=UserWarning)

# %% [1.3 Configuration]
# Expired / hospice discharge codes
EXCLUDED_DISCHARGE_IDS = [11, 13, 14, 19, 20, 21]

TARGET_MAP = {"<30": 1, ">30": 0, "NO": 0}

RANDOM_SEED = 42
OUTER_TEST_FOLDS = 5          # one fold out of 5 becomes the test set (20%)
CV_FOLDS = 5                  # folds used while tuning (also used for out-of-fold predictions)

MODEL_NAMES = ["rusboost","balanced_rf", "xgboost", "lightgbm"]

# Optuna budget per model (raise it for a more thorough search)
N_TRIALS = {"xgboost": 40, "lightgbm": 40, "balanced_rf": 1,"rusboost": 1}

# "optuna" = automatic search, "manual" = use MANUAL_PARAMS below
TUNING_MODE = {"balanced_rf": "optuna", "xgboost": "optuna", "lightgbm": "optuna", "rusboost": "optuna"}

# Your own hyper-parameters (only used for models set to "manual" above)
MANUAL_PARAMS = {
        "balanced_rf": {
                "n_estimators": 300,
                "max_depth": 15,
                "min_samples_leaf": 20,
                "min_samples_split": 10,
                "max_features": "sqrt",
                "criterion": "gini",
                "ccp_alpha": 0.0,},

    "xgboost": {"n_estimators": 400,
                "max_depth": 4,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.7,
                "min_child_weight": 5.0,
                "gamma": 0.5,
                "reg_alpha": 0.1,
                "reg_lambda": 5.0,
                "scale_pos_weight": 3.0},

    "lightgbm": {"n_estimators": 400,
                 "learning_rate": 0.05,
                 "num_leaves": 31,
                 "max_depth": -1,
                 "min_child_samples": 50,
                 "subsample": 0.8,
                 "colsample_bytree": 0.7,
                 "reg_alpha": 0.1,
                 "reg_lambda": 5.0,
                 "scale_pos_weight": 3.0},

    "rusboost": {"n_estimators": 150,
                 "learning_rate": 0.5,
                 "tree_depth": 4,
                 "min_samples_leaf": 10,
                 "sampling_strategy": "auto",
                 "replacement": False},
}

# Recall / accuracy trade-off controls
MIN_ACCURACY = 0.65           # keep accuracy >= this while pushing recall up
F1_TOLERANCE = 0.95           # keep F1 >= 95% of the best achievable F1

BOOTSTRAP_REPETITIONS = 1000
PERMUTATION_REPEATS = 3

# Calibration and website export
CALIBRATION_BINS = 10         # equal-size bins used for the calibration curve and ECE
EXPORT_DIR = "website_export" # folder that receives the files needed by the website

# %% [2. Load the Dataset]
import pandas as pd
from ucimlrepo import fetch_ucirepo

# Fetch the dataset
diabetes_130_us_hospitals_for_years_1999_2008 = fetch_ucirepo(id=296)

ids = diabetes_130_us_hospitals_for_years_1999_2008.data.ids
X = diabetes_130_us_hospitals_for_years_1999_2008.data.features
y = diabetes_130_us_hospitals_for_years_1999_2008.data.targets

df = pd.concat([ids, X, y], axis=1)
df_raw = df.copy()   # untouched copy, used in Section 15 to test the website code

print("Dataset shape:", df.shape)
df.head()

# %% [2. Load the Dataset]
from IPython.display import display

descriptions = {
    "encounter_id": "Unique hospital encounter ID; dropped before modeling.",
    "patient_nbr": "Patient ID used only for grouped splitting.",
    "race": "Patient's recorded race.",
    "gender": "Patient's recorded gender.",
    "age": "Patient age group.",
    "weight": "Patient's recorded weight.",
    "admission_type_id": "Coded admission type.",
    "discharge_disposition_id": "Coded discharge destination or status.",
    "admission_source_id": "Coded source of admission.",
    "time_in_hospital": "Number of hospital stay days.",
    "payer_code": "Healthcare payer code.",
    "medical_specialty": "Physician's medical specialty.",
    "num_lab_procedures": "Number of laboratory procedures.",
    "num_procedures": "Number of non-laboratory procedures.",
    "num_medications": "Number of medications recorded.",
    "number_outpatient": "Outpatient visits in the previous year.",
    "number_emergency": "Emergency visits in the previous year.",
    "number_inpatient": "Inpatient visits in the previous year.",
    "number_diagnoses": "Number of diagnoses recorded.",
    "diag_1": "Primary diagnosis code.",
    "diag_2": "Secondary diagnosis code.",
    "diag_3": "Additional diagnosis code.",
    "max_glu_serum": "Maximum glucose serum test result category.",
    "A1Cresult": "HbA1c test result category.",
    "change": "Whether diabetes medication changed.",
    "diabetesMed": "Whether diabetes medication was prescribed.",
    "readmitted": "Original readmission category: NO, >30, or <30.",
    "readmit_30": "Binary target: 1 = readmitted within 30 days; 0 = otherwise."
}

medication_columns = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide",
    "glimepiride", "acetohexamide", "glipizide", "glyburide",
    "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "troglitazone", "tolazamide", "examide",
    "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone"
]

data_dictionary = pd.DataFrame({
    "Column": list(descriptions.keys()),
    "Description": list(descriptions.values())
})

data_dictionary["Data Type"] = data_dictionary["Column"].map(df.dtypes.astype(str))
data_dictionary["Missing (%)"] = data_dictionary["Column"].map(
    (df.isna().mean() * 100).round(2)
)

data_dictionary.loc[len(data_dictionary)] = [
    "Medication columns (23)",
    "Medication status: No, Steady, Up, or Down.",
    df[medication_columns].dtypes.astype(str).mode()[0],
    round(df[medication_columns].isna().mean().mean() * 100, 2)
]

display(data_dictionary)

# %% [2.2 Duplicate Check]
# ---------- duplicate check ----------
print("Rows before:", len(df))

exact_duplicates = df.duplicated().sum()
duplicate_encounters = df["encounter_id"].duplicated().sum()
patients_with_repeats = (df["patient_nbr"].value_counts() > 1).sum()

print("Exact duplicate rows            :", exact_duplicates)
print("Duplicate encounter_id          :", duplicate_encounters)
print("Patients with several encounters:", patients_with_repeats)

# %% [3.1 Standardise Missing Values]
MISSING_VALUES = ["?", "NONE", "NULL", "NA", "N/A", ""]
LAB_COLUMNS = ["A1Cresult", "max_glu_serum"]

# 'None' (or an already-empty value) in the lab columns means "test not measured"
for col in LAB_COLUMNS:
    df[col] = df[col].fillna("Not Measured")
    df[col] = df[col].replace({"None": "Not Measured"})

# other placeholders become real missing values
for col in df.select_dtypes(include=["object", "string"]).columns:
    if col in LAB_COLUMNS:
        continue
    values = df[col].astype(np.str_).str.strip()
    values = values.where(df[col].notna(), np.nan)
    is_missing = values.str.upper().isin(MISSING_VALUES)
    df[col] = values.mask(is_missing, np.nan)

print(df[LAB_COLUMNS].apply(pd.Series.value_counts))
print()

# %% [3.2 Exclude Expired and Hospice Discharges]
rows_before = len(df)

df = df[~df['discharge_disposition_id'].isin(EXCLUDED_DISCHARGE_IDS)]

print("Rows before removing expired/hospice patients:", rows_before)
print("Rows after removing expired/hospice patients:", len(df))
print("Rows removed:", rows_before - len(df))

# %% [3.3 Create the Binary Target]
df['readmitted'] = df['readmitted'].astype(np.str_).str.strip().str.upper()

# labels that are not in TARGET_MAP would become NaN after the mapping, so show them first
unexpected_labels = df.loc[~df['readmitted'].isin(TARGET_MAP.keys()), 'readmitted'].unique()
print("Unexpected labels:", unexpected_labels)

df['readmit_30'] = df['readmitted'].map(TARGET_MAP)
print("Rows with an unmapped target:", df['readmit_30'].isna().sum())

print(df['readmit_30'].value_counts())
print("\nPositive rate:", round(df['readmit_30'].mean(), 4))

# %% [3.3 Create the Binary Target]
counts = df["readmit_30"].value_counts()
ax = counts.rename(index={0: "Not Readmitted", 1: "Readmitted"}).plot(kind="bar", rot=0, title="30-Day Readmission Class Distribution")

for i, v in enumerate(counts.sort_index()):
    ax.text(i, v, f"{v:,} ({v/counts.sum()*100:.1f}%)", ha="center", va="bottom")

plt.xlabel("Patient Class")
plt.ylabel("Number of Patients")
plt.tight_layout()
plt.show()

# %% [3.4 Separate Features, Target, and Patient Groups]
missing_summary = pd.DataFrame({
    "Feature": df.columns,
    "Missing_Count": df.isna().sum().values,
    "Missing_Percent": (df.isna().mean() * 100).round(2).values,
    "Data_Type": df.dtypes.astype(str).values
})


# Use the existing missing_summary DataFrame

missing_summary = missing_summary.sort_values(
    "Missing_Percent", ascending=False
)

display(missing_summary)

missing_plot = missing_summary[
    missing_summary["Missing_Percent"] > 0
]

plt.figure(figsize=(10, 5))
sns.barplot(
    data=missing_plot,
    x="Missing_Percent",
    y="Feature",
    color="steelblue"
)
plt.title("Percentage of Missing Values by Feature")
plt.xlabel("Missing Values (%)")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

# %% [3.4 Separate Features, Target, and Patient Groups]
for col in df.columns:
    print(f"\n{'='*60}")
    print(f"Feature: {col}")
    print(f"Data type: {df[col].dtype}")
    print(f"Number of unique values: {df[col].nunique()}")
    print("Unique values:")

    print(df[col].unique())

# %% [3.4 Separate Features, Target, and Patient Groups]
y = df['readmit_30'].reset_index(drop=True)
groups = df['patient_nbr'].astype(np.str_).reset_index(drop=True)

drop_columns = ['encounter_id', 'patient_nbr', 'readmitted', 'readmit_30',
                'weight', 'examide', 'citoglipton']

X = df.drop(columns=drop_columns).reset_index(drop=True)

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Unique patients:", groups.nunique())

# %% [3.5 Handling Missing Values in `payer_code` and `medical_specialty`]
# # ---------- payer_code and medical_specialty: fill the missing values in X ----------
# X["payer_code_missing"] = X["payer_code"].isna().astype(int)
# X["medical_specialty_missing"] = X["medical_specialty"].isna().astype(int)

# X["payer_code"] = X["payer_code"].fillna("Unknown")
# X["medical_specialty"] = X["medical_specialty"].fillna("Unknown")

# top_specialties = X["medical_specialty"].value_counts().head(10).index
# X["medical_specialty"] = X["medical_specialty"].where(
#     X["medical_specialty"].isin(top_specialties), "Other")

# X.isnull().sum()
