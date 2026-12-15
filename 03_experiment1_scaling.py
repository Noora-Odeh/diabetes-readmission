"""Experiment 1: raw vs scaled features for distance-based models (Decision Tree as a control)."""

import os

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from common import SEED, build_preprocessor, feature_columns, load_train_val, sample_rows, to_xy

os.makedirs("results", exist_ok=True)

sub, val = load_train_val()
X_tr, y_tr = to_xy(sub)
X_val, y_val = to_xy(val)
numeric, categorical = feature_columns(sub)

# SVM is slow on 63k rows, so all models use the same 10,000-row training sample
X_tr_s, y_tr_s = sample_rows(X_tr, y_tr, min(10000, len(X_tr)))

models = {
    "KNN (k=51)": KNeighborsClassifier(n_neighbors=51),
    "SVM (RBF)": SVC(kernel="rbf", random_state=SEED),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=SEED),
}

rows = []
for name, model in models.items():
    for scale in [False, True]:
        pipe = Pipeline([("prep", build_preprocessor(numeric, categorical, scale=scale)),
                         ("model", clone(model))])
        pipe.fit(X_tr_s, y_tr_s)
        if name.startswith("SVM"):
            scores = pipe.decision_function(X_val)
        else:
            scores = pipe.predict_proba(X_val)[:, 1]
        rows.append({"model": name,
                     "scaling": "scaled" if scale else "raw",
                     "ROC-AUC": round(roc_auc_score(y_val, scores), 4)})
        print(rows[-1])

exp1 = pd.DataFrame(rows).pivot(index="model", columns="scaling", values="ROC-AUC")
exp1["difference"] = exp1["scaled"] - exp1["raw"]
exp1.to_csv("results/experiment1_scaling.csv")
print("\n", exp1)
print("Saved: results/experiment1_scaling.csv")