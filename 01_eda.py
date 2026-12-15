"""Exploratory data analysis: missing values, class balance, outliers, repeated patients, data dictionary."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import NUMERIC_COLS, load_clean, read_raw

os.makedirs("results", exist_ok=True)

raw = read_raw()
df = load_clean()

# 1) Missing values (raw data, before cleaning)
missing = raw.isna().mean() * 100
m = missing[missing > 0].sort_values(ascending=False)
print("\nMissing values (%):\n", m.round(2).to_string())

plt.figure(figsize=(7, 4))
plt.bar(m.index, m.values, color="#4C72B0")
for i, v in enumerate(m.values):
    plt.text(i, v, f"{v:.1f}%", ha="center", va="bottom")
plt.ylabel("% missing")
plt.title("Missing values per column (before cleaning)")
plt.xticks(rotation=30, ha="right")
plt.ylim(0, 110)
plt.tight_layout()
plt.savefig("results/missing_values.png", dpi=150)
plt.close()

# 2) Class distribution
counts = df["y"].value_counts().sort_index()
print("\nClass distribution:\n", counts.to_string())

plt.figure(figsize=(6, 4))
plt.bar(["Not readmitted <30 days (0)", "Readmitted <30 days (1)"],
        counts.values, color=["#4C72B0", "#DD8452"])
for i, v in enumerate(counts.values):
    plt.text(i, v, f"{v:,}\n({v / counts.sum():.1%})", ha="center", va="bottom")
plt.ylabel("Number of encounters")
plt.title("Class distribution")
plt.ylim(0, counts.max() * 1.15)
plt.tight_layout()
plt.savefig("results/class_distribution.png", dpi=150)
plt.close()

# 3) Outliers (boxplots + IQR rule)
fig, axes = plt.subplots(2, 5, figsize=(16, 6))
for ax, col in zip(axes.flat, NUMERIC_COLS):
    ax.boxplot(df[col])
    ax.set_title(col, fontsize=9)
axes.flat[-1].axis("off")
plt.suptitle("Numeric features: outliers")
plt.tight_layout()
plt.savefig("results/outliers.png", dpi=150)
plt.close()

print("\nOutliers (IQR rule):")
for col in NUMERIC_COLS:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
    print(f"  {col:22s} {n_out:6d} ({n_out / len(df):.1%})")

# 4) Repeated patients (why we need a group split)
visits = df["patient_nbr"].value_counts()
print("\nUnique patients:", len(visits))
print("Patients with more than one visit:", (visits > 1).sum())
print("Max visits for one patient:", visits.max())

# 5) Data dictionary
meaning = {
    "encounter_id": "Unique ID of the hospital visit",
    "patient_nbr": "Unique ID of the patient",
    "race": "Patient race",
    "gender": "Patient gender",
    "age": "Age group in 10-year bins, e.g. [70-80)",
    "weight": "Weight in pounds",
    "admission_type_id": "Type of admission (e.g. emergency, urgent, elective)",
    "discharge_disposition_id": "Where the patient went after discharge (home, transfer, expired...)",
    "admission_source_id": "Source of admission (e.g. physician referral, emergency room)",
    "time_in_hospital": "Days between admission and discharge (1-14)",
    "payer_code": "Insurance / payer",
    "medical_specialty": "Specialty of the admitting physician",
    "num_lab_procedures": "Number of lab tests during the visit",
    "num_procedures": "Number of procedures other than lab tests",
    "num_medications": "Number of distinct medications given",
    "number_outpatient": "Outpatient visits in the year before",
    "number_emergency": "Emergency visits in the year before",
    "number_inpatient": "Inpatient admissions in the year before",
    "diag_1": "Primary diagnosis (ICD-9 code)",
    "diag_2": "Secondary diagnosis (ICD-9 code)",
    "diag_3": "Additional diagnosis (ICD-9 code)",
    "number_diagnoses": "Number of diagnoses recorded",
    "max_glu_serum": "Glucose serum test result (None = not measured)",
    "A1Cresult": "HbA1c test result (None = not measured)",
    "change": "Was diabetes medication changed (Ch / No)",
    "diabetesMed": "Was any diabetes medication prescribed (Yes / No)",
    "readmitted": "Readmission: <30 days, >30 days, or NO",
}
action = {
    "encounter_id": "Dropped (ID, no medical meaning)",
    "patient_nbr": "Not a feature; used for group split",
    "weight": "Dropped (96.9% missing)",
    "payer_code": "Dropped (39.6% missing, not clinical)",
    "age": "Converted to number (bin midpoint)",
    "diag_1": "Grouped into 9 disease categories",
    "diag_2": "Grouped into 9 disease categories",
    "diag_3": "Grouped into 9 disease categories",
    "discharge_disposition_id": "Rows with expired/hospice removed; one-hot",
    "examide": "Dropped (constant)",
    "citoglipton": "Dropped (constant)",
    "readmitted": "Target: y = 1 if <30, else 0",
}
dictionary = pd.DataFrame({
    "column": raw.columns,
    "meaning": [meaning.get(c, "Diabetes drug: No / Steady / Up / Down") for c in raw.columns],
    "type": ["ID" if c in ("encounter_id", "patient_nbr")
             else "target" if c == "readmitted"
             else "numeric" if c in NUMERIC_COLS
             else "categorical" for c in raw.columns],
    "n_unique": [raw[c].nunique() for c in raw.columns],
    "missing_%": [round(raw[c].isna().mean() * 100, 1) for c in raw.columns],
    "action": [action.get(c, "Kept") for c in raw.columns],
})
dictionary.to_csv("results/data_dictionary.csv", index=False)

print("\nSaved: results/missing_values.png, class_distribution.png, outliers.png, data_dictionary.csv")