"""Shared data loading, cleaning, splitting and preprocessing for all scripts."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_PATH = "diabetic_data.csv"

# discharge_disposition_id codes for expired or hospice patients (cannot be readmitted)
EXPIRED_OR_HOSPICE = [11, 13, 14, 19, 20, 21]

NUMERIC_COLS = ["age", "time_in_hospital", "num_lab_procedures", "num_procedures",
                "num_medications", "number_outpatient", "number_emergency",
                "number_inpatient", "number_diagnoses"]
ID_COLS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
NOT_FEATURES = ["y", "readmitted", "patient_nbr"]


def read_raw(path=DATA_PATH):
    # "?" means missing; keep "None" as a real value (test not performed)
    return pd.read_csv(path, na_values="?", keep_default_na=False, low_memory=False)


def group_diagnosis(code):
    """Group ICD-9 codes into 9 disease categories (Strack et al., 2014)."""
    if pd.isna(code):
        return "Missing"
    code = str(code)
    if code.startswith(("V", "E")):
        return "Other"
    value = float(code)
    if 390 <= value <= 459 or int(value) == 785:
        return "Circulatory"
    if 460 <= value <= 519 or int(value) == 786:
        return "Respiratory"
    if 520 <= value <= 579 or int(value) == 787:
        return "Digestive"
    if int(value) == 250:
        return "Diabetes"
    if 800 <= value <= 999:
        return "Injury"
    if 710 <= value <= 739:
        return "Musculoskeletal"
    if 580 <= value <= 629 or int(value) == 788:
        return "Genitourinary"
    if 140 <= value <= 239:
        return "Neoplasms"
    return "Other"


def load_clean(path=DATA_PATH, verbose=True):
    """Row-wise cleaning rules only (nothing is learned from the data here)."""
    df = read_raw(path)
    df["y"] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(columns=["weight", "payer_code", "encounter_id"])

    before = len(df)
    df = df[~df["discharge_disposition_id"].isin(EXPIRED_OR_HOSPICE)]
    removed = before - len(df)

    df["age"] = df["age"].str.strip("[)").str.split("-").str[0].astype(int) + 5
    for col in ["diag_1", "diag_2", "diag_3"]:
        df[col] = df[col].apply(group_diagnosis)

    constant_cols = [c for c in df.columns if df[c].nunique() <= 1]
    df = df.drop(columns=constant_cols)

    if verbose:
        print("Removed expired/hospice rows:", removed)
        print("Constant columns dropped:", constant_cols)
        print("Clean data:", df.shape, "positive rate:", round(df["y"].mean() * 100, 2), "%")
    return df


def group_split(df, seed=SEED):
    """Stratified 80/20 split where all visits of one patient stay on the same side."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    a_idx, b_idx = next(sgkf.split(df, df["y"], groups=df["patient_nbr"]))
    return df.iloc[a_idx], df.iloc[b_idx]


def feature_columns(df):
    categorical = [c for c in df.columns if c not in NUMERIC_COLS + NOT_FEATURES]
    return NUMERIC_COLS, categorical


def to_xy(df):
    numeric, categorical = feature_columns(df)
    X = df[numeric + categorical].copy()
    X[ID_COLS] = X[ID_COLS].astype(str)
    return X, df["y"]


def load_train_test(verbose=True):
    """Clean data -> train / test (test is only for the final evaluation)."""
    df = load_clean(verbose=verbose)
    train, test = group_split(df)
    shared = set(train["patient_nbr"]) & set(test["patient_nbr"])
    if verbose:
        print("Train:", train.shape, "Test:", test.shape, "Shared patients:", len(shared))
    return train, test


def load_train_val(verbose=True):
    """Split the training set again into sub-train / validation for experiments."""
    train, _ = load_train_test(verbose=verbose)
    sub, val = group_split(train)
    return sub, val


def build_preprocessor(numeric_cols, categorical_cols, scale=True):
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    categorical_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=50, sparse_output=False)),
    ]
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), numeric_cols),
        ("cat", Pipeline(categorical_steps), categorical_cols),
    ])


def sample_rows(X, y, n, seed=SEED):
    idx = np.random.default_rng(seed).choice(len(X), n, replace=False)
    return X.iloc[idx], y.iloc[idx]