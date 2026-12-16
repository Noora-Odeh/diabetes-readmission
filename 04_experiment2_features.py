"""Experiment 2: all features vs SelectKBest vs PCA, plus the list of selected features."""

import os
import warnings

import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from common import SEED, build_preprocessor, feature_columns, load_train_val, sample_rows, to_xy

# one-hot columns that are all zero in the sample give harmless "constant feature" warnings
warnings.filterwarnings("ignore", message="Features .* are constant")
warnings.filterwarnings("ignore", message="invalid value encountered in divide")

os.makedirs("results", exist_ok=True)

sub, val = load_train_val()
X_tr, y_tr = to_xy(sub)
X_val, y_val = to_xy(val)
numeric, categorical = feature_columns(sub)
X_tr_s, y_tr_s = sample_rows(X_tr, y_tr, min(10000, len(X_tr)))

setups = {
    "All features": None,
    "SelectKBest (k=30)": SelectKBest(f_classif, k=30),
    "PCA (20 components)": PCA(n_components=20, random_state=SEED),
}
models = {
    "KNN (k=51)": KNeighborsClassifier(n_neighbors=51),
    "Logistic Regression": LogisticRegression(max_iter=1000),
}

rows = []
for setup_name, selector in setups.items():
    for model_name, model in models.items():
        # selection / PCA sit inside the pipeline, so they are fitted on training data only
        steps = [("prep", build_preprocessor(numeric, categorical, scale=True))]
        if selector is not None:
            steps.append(("select", clone(selector)))
        steps.append(("model", clone(model)))
        pipe = Pipeline(steps).fit(X_tr_s, y_tr_s)

        scores = pipe.predict_proba(X_val)[:, 1]
        n_features = pipe[:-1].transform(X_val.iloc[:1]).shape[1]
        rows.append({"setup": setup_name, "model": model_name, "n_features": n_features,
                     "ROC-AUC": round(roc_auc_score(y_val, scores), 4)})
        print(rows[-1])

exp2 = pd.DataFrame(rows).pivot(index="setup", columns="model", values="ROC-AUC")
exp2.to_csv("results/experiment2_features.csv")
print("\n", exp2)

# Which 30 features were selected?
kbest = Pipeline([("prep", build_preprocessor(numeric, categorical, scale=True)),
                  ("select", SelectKBest(f_classif, k=30))]).fit(X_tr_s, y_tr_s)
names = kbest.named_steps["prep"].get_feature_names_out()
mask = kbest.named_steps["select"].get_support()
selected = pd.DataFrame({
    "feature": names[mask],
    "F_score": kbest.named_steps["select"].scores_[mask].round(1),
}).sort_values("F_score", ascending=False).reset_index(drop=True)
selected.to_csv("results/selected_features.csv", index=False)

print("\nTop 15 selected features:\n", selected.head(15).to_string())
print("Saved: results/experiment2_features.csv, results/selected_features.csv")