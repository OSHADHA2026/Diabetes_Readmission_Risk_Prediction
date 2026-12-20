# MEMBER 2 - EDA & FEATURE ENGINEERING
# Pipeline : Data analysis -> Feature creation -> Engineered dataset

# %% [4.1 Define Column Groups]
X_fe = X.copy()

medication_columns = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"
]

medication_groups = {
    "sulfonylurea": ["chlorpropamide", "glimepiride", "acetohexamide", "glipizide",
                     "glyburide", "tolbutamide", "tolazamide"],
    "tzd": ["pioglitazone", "rosiglitazone", "troglitazone"],
    "other_oral": ["acarbose", "miglitol", "repaglinide", "nateglinide"],
    "combo": ["glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
              "metformin-rosiglitazone", "metformin-pioglitazone"],
}

numeric_columns = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"
]

active_states = ["Steady", "Up", "Down"]    # the drug is being given
changed_states = ["Up", "Down"]             # the dose was changed

# medications given in fewer than 1% of encounters: their separate columns are dropped after the
# medication summary features are built (Section 4.5), and those summaries still count them
rarely_used_medications = [
    "chlorpropamide", "nateglinide", "acetohexamide", "tolbutamide", "acarbose", "miglitol",
    "troglitazone", "tolazamide", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]

# %% [4.2 Numeric Distributions, Outliers, and Correlations]
numerical_features = pd.Index(numeric_columns)

print(numerical_features)
for feature in numerical_features:
    print(feature)
    plt.figure(figsize=(8, 5))
    sns.histplot(X[feature], kde=True, bins=30, color='blue')
    plt.title(f'Distribution of {feature}')
    plt.xlabel(feature)
    plt.ylabel('Frequency')
    plt.show()

# %% [4.2 Numeric Distributions, Outliers, and Correlations]
outlier_summary = []

for col in numerical_features:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = ((df[col] < lower_bound) |
                (df[col] > upper_bound)).sum()

    outlier_percentage = (outliers / len(df)) * 100

    outlier_summary.append({
        "Feature": col,
        "Outliers": outliers,
        "Outlier %": outlier_percentage,
        "Lower Bound": lower_bound,
        "Upper Bound": upper_bound
    })

outlier_df = pd.DataFrame(outlier_summary)

display(
    outlier_df.sort_values(
        "Outlier %",
        ascending=False
    ).round(3)
)

# %% [4.2 Numeric Distributions, Outliers, and Correlations]
for col in numerical_features:

    plt.figure(figsize=(8, 4))

    sns.boxplot(x=df[col])

    plt.title(f"Boxplot - {col}")
    plt.xlabel(col)
    plt.show()

# %% [4.2 Numeric Distributions, Outliers, and Correlations]
# Create correlation matrix
correlation_matrix = df.select_dtypes(include="number").drop(
    columns=["encounter_id", "patient_nbr"], errors="ignore"
).corr()

# Plot correlation matrix
plt.figure(figsize=(14, 10))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    linewidths=0.5
)

plt.title("Correlation Matrix of Numerical Features")
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()

plt.show()

# %% [4.3 Numeric Columns and Age Transformation]
for col in numeric_columns:
    X_fe[col] = pd.to_numeric(X_fe[col], errors="coerce")

# age: "[50-60)" -> 55
bounds = X_fe["age"].astype(np.str_).str.extract(r"\[(\d+)-(\d+)\)").astype(np.float64)
X_fe["age_mid"] = (bounds[0] + bounds[1]) / 2
X_fe = X_fe.drop(columns=["age"])

# %% [4.4 Group ICD-9 Diagnosis Codes]
diag_cols = ["diag_1", "diag_2", "diag_3"]

# group names, in the same order as the conditions inside the loop below
group_names = [
    "Missing", "Supplementary", "External_Cause", "Other",
    "Diabetes", "Circulatory", "Respiratory", "Digestive", "Genitourinary",
    "Infectious", "Neoplasms", "Endocrine_Metabolic", "Blood", "Mental",
    "Nervous_Sense_Organs", "Circulatory", "Respiratory", "Digestive",
    "Genitourinary", "Pregnancy", "Skin", "Musculoskeletal", "Congenital",
    "Perinatal", "Symptoms_Signs", "Injury_Poisoning",
]

for col in diag_cols:
    raw = X_fe[col]
    text = raw.astype(np.str_).str.strip().str.upper()

    is_missing = raw.isna()
    is_v_code = text.str.startswith("V") & ~is_missing
    is_e_code = text.str.startswith("E") & ~is_missing
    number = np.trunc(pd.to_numeric(text.where(~(is_missing | is_v_code | is_e_code)),
                                    errors="coerce"))

    conditions = [
        is_missing,                       # Missing
        is_v_code,                        # Supplementary
        is_e_code,                        # External_Cause
        number.isna(),                    # not a number -> Other
        number == 250,                    # Diabetes
        number == 785,                    # Circulatory
        number == 786,                    # Respiratory
        number == 787,                    # Digestive
        number == 788,                    # Genitourinary
        number.between(1, 139),           # Infectious
        number.between(140, 239),         # Neoplasms
        number.between(240, 279),         # Endocrine_Metabolic
        number.between(280, 289),         # Blood
        number.between(290, 319),         # Mental
        number.between(320, 389),         # Nervous_Sense_Organs
        number.between(390, 459),         # Circulatory
        number.between(460, 519),         # Respiratory
        number.between(520, 579),         # Digestive
        number.between(580, 629),         # Genitourinary
        number.between(630, 679),         # Pregnancy
        number.between(680, 709),         # Skin
        number.between(710, 739),         # Musculoskeletal
        number.between(740, 759),         # Congenital
        number.between(760, 779),         # Perinatal
        number.between(780, 799),         # Symptoms_Signs
        number.between(800, 999),         # Injury_Poisoning
    ]
    X_fe[col + "_group"] = np.select(conditions, group_names, default="Other")

group_cols = [c + "_group" for c in diag_cols]
X_fe["diagnosis_count"] = X_fe[diag_cols].notna().sum(axis=1).astype(np.float64)
X_fe["distinct_diagnosis_groups"] = (
    X_fe[group_cols].replace("Missing", np.nan).nunique(axis=1).astype(np.float64)
)

X_fe = X_fe.drop(columns=diag_cols)

# %% [4.5 Medication Features]
meds = [c for c in medication_columns if c in X_fe.columns]

for col in meds:
    cleaned = X_fe[col].astype(np.str_).str.strip().str.title()
    X_fe[col] = cleaned.where(X_fe[col].notna(), np.nan)    # keep missing as missing

status = X_fe[meds]

X_fe["active_medication_count"] = status.isin(active_states).sum(axis=1).astype(np.float64)
X_fe["medication_change_count"] = status.isin(changed_states).sum(axis=1).astype(np.float64)
X_fe["medication_status_missing_count"] = status.isna().sum(axis=1).astype(np.float64)

known = status["insulin"].notna()
X_fe["insulin_used"] = status["insulin"].isin(active_states).astype(np.float64).where(known, np.nan)
X_fe["insulin_changed"] = status["insulin"].isin(changed_states).astype(np.float64).where(known, np.nan)

for group_name, members in medication_groups.items():
    members = [m for m in members if m in meds]
    if not members:
        continue
    known = status[members].notna().any(axis=1)
    on = status[members].isin(active_states).any(axis=1).astype(np.float64)
    changed = status[members].isin(changed_states).any(axis=1).astype(np.float64)
    X_fe[group_name + "_on"] = on.where(known, np.nan)
    X_fe[group_name + "_changed"] = changed.where(known, np.nan)

# drop the separate columns of the rarely used medications (the summary features above still count them)
X_fe = X_fe.drop(columns=rarely_used_medications)

# %% [4.6 Visit Features, Per-Day Ratios, and Categorical IDs]
# prior visits
visit_cols = ["number_outpatient", "number_emergency", "number_inpatient"]

X_fe["total_prior_visits"] = X_fe[visit_cols].sum(axis=1, min_count=1)
X_fe["prior_visit_fields_missing"] = X_fe[visit_cols].isna().sum(axis=1).astype(np.float64)

X_fe["has_prior_inpatient"] = (X_fe["number_inpatient"] > 0).astype(np.float64).where(
    X_fe["number_inpatient"].notna(), np.nan
)
X_fe["inpatient_share"] = X_fe["number_inpatient"] / (X_fe["total_prior_visits"] + 1)

# per-day ratios
days = X_fe["time_in_hospital"].where(X_fe["time_in_hospital"] > 0)
X_fe["medications_per_day"] = X_fe["num_medications"] / days
X_fe["lab_procedures_per_day"] = X_fe["num_lab_procedures"] / days
X_fe["procedures_per_day"] = X_fe["num_procedures"] / days

# ID columns are categories, not numbers
for col in ["admission_type_id", "discharge_disposition_id", "admission_source_id"]:
    X_fe[col] = X_fe[col].astype(np.str_).where(X_fe[col].notna(), np.nan)

# %% [4.7 Feature Engineering Verification]
print("Columns before:", X.shape[1])
print("Columns after :", X_fe.shape[1])

new_columns = [c for c in X_fe.columns if c not in X.columns]
print("\nNew columns:")
print(new_columns)

X_fe[new_columns].head()

# %% [4.7 Feature Engineering Verification]

feature_decisions = pd.DataFrame([
    {
        "Feature": "age_mid",
        "Reason": "Convert age intervals into a numeric representation",
        "Alternative": "One-hot encode age groups",
        "Limitation": "Midpoints approximate age within each interval"
    },
    {
        "Feature": "diag_1_group, diag_2_group, diag_3_group",
        "Reason": "Reduce high-cardinality ICD-9 diagnosis codes",
        "Alternative": "Use original diagnosis codes",
        "Limitation": "Grouping loses diagnosis-level detail"
    },
    {
        "Feature": "active_medication_count",
        "Reason": "Summarize treatment complexity",
        "Alternative": "Use individual medication statuses only",
        "Limitation": "Medication count does not measure severity directly"
    },
    {
        "Feature": "medication_change_count",
        "Reason": "Capture recorded treatment adjustments",
        "Alternative": "Use individual medication changes",
        "Limitation": "Changes may reflect clinical decisions, not only risk"
    },
    {
        "Feature": "total_prior_visits",
        "Reason": "Represent previous healthcare utilization",
        "Alternative": "Use separate visit counts only",
        "Limitation": "Different visit types have different clinical meanings"
    },
    {
        "Feature": "medications_per_day",
        "Reason": "Normalize medication count by hospital stay duration",
        "Alternative": "Use medication count and duration separately",
        "Limitation": "This is a ratio of recorded counts, not actual daily doses"
    }
])

display(feature_decisions)

# %% [4.8 Preprocessing and Feature-Engineering Decision Audit]
preprocessing_decisions = pd.DataFrame([
    {
        "Area": "Missing numeric values",
        "Decision": "Median imputation plus missing-value indicators",
        "Reason": "Robust for skewed count variables and preserves evidence that a value was missing",
        "Leakage control": "Fitted separately on each training fold"
    },
    {
        "Area": "Missing categorical values",
        "Decision": "Explicit __MISSING__ category",
        "Reason": "Missingness may carry information and no category is silently invented",
        "Leakage control": "Fitted separately on each training fold"
    },
    {
        "Area": "Lab test None",
        "Decision": "Keep as Not Measured",
        "Reason": "Represents a test that was not ordered/measured, not an unknown value",
        "Leakage control": "Fixed dataset meaning; no target information used"
    },
    {
        "Area": "Outlying count values",
        "Decision": "Retain; RobustScaler reduces scale sensitivity",
        "Reason": "Large utilisation counts can be real high-need encounters; deleting them would remove useful cases",
        "Leakage control": "Scaler fitted on training data only"
    },
    {
        "Area": "High-cardinality diagnosis codes",
        "Decision": "Map to broad ICD-9 groups only; the raw code columns are not used",
        "Reason": "Keeps clinically meaningful structure; the raw codes added about 750 one-hot columns without improving cross-validated ROC-AUC",
        "Leakage control": "Deterministic row-level mapping"
    },
    {
        "Area": "Rare categorical levels",
        "Decision": "OneHotEncoder with min_frequency=300",
        "Reason": "Avoids unstable splits from very small categories and keeps the model at about 190 inputs; moving from 20 to 300 did not change cross-validated ROC-AUC or recall",
        "Leakage control": "Category frequencies learned on training folds only"
    },
    {
        "Area": "Rarely prescribed medications",
        "Decision": "Drop the 13 medication columns that are 'No' in more than 99% of encounters",
        "Reason": "They only add almost-empty one-hot columns; their information stays in the medication count features",
        "Leakage control": "Chosen from feature frequencies only; no target information used"
    },
    {
        "Area": "Class imbalance",
        "Decision": "Compare imbalance-aware models and select threshold from development out-of-fold predictions",
        "Reason": "The positive class is less frequent and recall matters for follow-up prioritisation",
        "Leakage control": "No threshold is selected using test labels"
    }
])

display(preprocessing_decisions)

# %% [4.8 Preprocessing and Feature-Engineering Decision Audit]
# Compact evidence for the categorical handling decision.
category_audit = []

for col in X.select_dtypes(exclude=np.number).columns:
    counts = X[col].fillna("__MISSING__").astype(str).value_counts()
    category_audit.append({
        "Feature": col,
        "Unique levels": int(counts.size),
        "Levels below 20 rows": int((counts < 20).sum()),
        "Most common level share (%)": round(counts.iloc[0] / len(X) * 100, 2)
    })

category_audit = pd.DataFrame(category_audit).sort_values(
    ["Levels below 20 rows", "Unique levels"], ascending=False
)
display(category_audit.head(15))

# ############################################################################
# PART B - target-based EDA on the development cohort. Run AFTER the train/test split in file 03 (needs dev_idx, y_dev)
# ############################################################################

# %% [5.1 Development-Cohort Categorical and Target-Based EDA]
# Keep the original, un-engineered development rows for interpretable EDA.
eda_df = X.iloc[dev_idx].reset_index(drop=True).copy()
eda_df["readmit_30"] = y_dev

categorical_cols = [
    "race",
    "gender",
    "admission_type_id",
    "A1Cresult",
    "max_glu_serum"
]

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()

for i, col in enumerate(categorical_cols):
    counts = eda_df[col].fillna("Missing").astype(str).value_counts().head(10)

    sns.barplot(x=counts.values, y=counts.index, ax=axes[i], color="steelblue")
    axes[i].set_title(col)
    axes[i].set_xlabel("Development encounters")
    axes[i].set_ylabel("")

for j in range(len(categorical_cols), len(axes)):
    axes[j].axis("off")

plt.tight_layout()
plt.show()

# %% [5.1 Development-Cohort Categorical and Target-Based EDA]
eda_features = [
    "age",
    "race",
    "admission_type_id",
    "A1Cresult",
    "max_glu_serum",
    "number_inpatient"
]

target_eda_rows = []

for col in eda_features:
    summary = (
        eda_df.groupby(col, dropna=False)["readmit_30"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "Readmission_Rate", "count": "Encounters"})
    )

    # Small categories are retained in the data but not emphasised in the chart.
    chart_data = summary[summary["Encounters"] >= 50].copy()
    display(chart_data.sort_values("Readmission_Rate", ascending=False))

    plt.figure(figsize=(9, 4))
    sns.barplot(
        data=chart_data,
        x="Readmission_Rate",
        y=chart_data[col].astype(str),
        color="steelblue"
    )
    plt.title(f"30-Day Readmission Rate by {col} (Development Cohort)")
    plt.xlabel("Observed readmission rate")
    plt.ylabel(col)
    plt.tight_layout()
    plt.show()

    if not chart_data.empty:
        highest = chart_data.loc[chart_data["Readmission_Rate"].idxmax()]
        target_eda_rows.append({
            "Feature": col,
            "Highest observed group": str(highest[col]),
            "Rate": round(highest["Readmission_Rate"], 4),
            "Group encounters": int(highest["Encounters"]),
            "Interpretation": "Descriptive pattern only; assess this feature in the model."
        })

target_eda_summary = pd.DataFrame(target_eda_rows)
display(target_eda_summary)
