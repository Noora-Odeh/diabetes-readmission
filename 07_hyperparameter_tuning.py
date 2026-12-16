"""Experiment 3: hyperparameter tuning with grouped 5-fold cross-validation (training set only)."""

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from common import SEED, build_preprocessor, feature_columns, load_train_test, to_xy

warnings.filterwarnings("ignore", message="Unknown solver options")
os.makedirs("results", exist_ok=True)

# Tuning uses the training set only; the test set stays untouched
train, _ = load_train_test()
X, y = to_xy(train)
groups = train["patient_nbr"]
numeric, categorical = feature_columns(train)

# All visits of a patient stay in the same fold
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

results = []


def evaluate(name, parameter, value, model):
    # preprocessing is inside the pipeline, so it is refitted on the training folds of each split
    pipe = Pipeline([("prep", build_preprocessor(numeric, categorical, scale=True)),
                     ("model", model)])
    scores = cross_validate(pipe, X, y, groups=groups, cv=cv, scoring="roc_auc",
                            return_train_score=True, n_jobs=-1)
    row = {"Model": name, "Parameter": parameter, "Value": str(value),
           "Train_ROC_AUC": scores["train_score"].mean(),
           "CV_ROC_AUC": scores["test_score"].mean(),
           "CV_ROC_AUC_std": scores["test_score"].std()}
    results.append(row)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row


depths = [2, 4, 6, 8, 12, 20, None]
tree_rows = [evaluate("Decision Tree", "max_depth", d,
                      DecisionTreeClassifier(max_depth=d, random_state=SEED)) for d in depths]

ks = [1, 5, 15, 51, 101, 201]
knn_rows = [evaluate("KNN", "n_neighbors", k, KNeighborsClassifier(n_neighbors=k)) for k in ks]

for d in [5, 10, 20, None]:
    evaluate("Random Forest", "max_depth", d,
             RandomForestClassifier(n_estimators=100, max_depth=d, random_state=SEED, n_jobs=-1))

for c in [0.01, 0.1, 1, 10]:
    evaluate("Logistic Regression", "C", c,
             LogisticRegression(C=c, max_iter=1000, random_state=SEED))

# Underfitting / overfitting plots: training vs cross-validation ROC-AUC
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, rows, labels, title, xlabel in [
    (axes[0], tree_rows, [str(d) for d in depths], "Decision Tree", "max_depth (None = unlimited)"),
    (axes[1], knn_rows, [str(k) for k in ks], "KNN", "k (number of neighbors)"),
]:
    ax.plot(labels, [r["Train_ROC_AUC"] for r in rows], marker="o", label="Training")
    ax.errorbar(labels, [r["CV_ROC_AUC"] for r in rows], yerr=[r["CV_ROC_AUC_std"] for r in rows],
                marker="o", capsize=3, label="Cross-validation (mean ± std)")
    ax.set_title(f"{title}: underfitting vs overfitting")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("ROC-AUC")
    ax.grid(alpha=0.3)
    ax.legend()
plt.tight_layout()
plt.savefig("results/exp3_under_overfitting.png", dpi=150)
plt.close()

results_df = pd.DataFrame(results)
results_df.to_csv("results/exp3_tuning_results.csv", index=False)

best = results_df.loc[results_df.groupby("Model")["CV_ROC_AUC"].idxmax()]
best.to_csv("results/exp3_best_models.csv", index=False)
print("\nBest configuration per model (by cross-validated ROC-AUC):")
print(best.round(4).to_string(index=False))