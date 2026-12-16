import os
import warnings
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from common import (
    load_train_val,
    to_xy,
    feature_columns,
    build_preprocessor,
    SEED
)

warnings.filterwarnings("ignore", message="Unknown solver options")

os.makedirs("results", exist_ok=True)

rng = np.random.default_rng(SEED)

train, val = load_train_val()

X_train, y_train = to_xy(train)
X_val, y_val = to_xy(val)

numeric, categorical = feature_columns(train)

preprocessor = build_preprocessor(
    numeric, categorical, scale=True
)

X_train_p = preprocessor.fit_transform(X_train)

models = {
    "Decision Tree": (
        DecisionTreeClassifier(
            max_depth=6,
            random_state=SEED
        ),
        0.15
    ),

    "Random Forest": (
        RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=SEED,
            n_jobs=-1
        ),
        0.14
    ),

    "Logistic Regression": (
        LogisticRegression(
            C=0.1,
            max_iter=1000,
            random_state=SEED
        ),
        0.14
    )
}

scenarios = {
    "Clean Data": (X_val.copy(), y_val.copy())
}

X_missing = X_val.copy()

for col in X_missing.columns:

    mask = rng.random(len(X_missing)) < 0.10

    X_missing.loc[mask, col] = np.nan

scenarios["Missing Values"] = (
    X_missing, y_val.copy()
)

X_noise = X_val.copy()

for col in numeric:

    std = X_train[col].std()

    if pd.notna(std) and std > 0:

        noise = rng.normal(
            loc=0,
            scale=0.1 * std,
            size=len(X_noise)
        )

        X_noise[col] = (
            X_noise[col].astype(float) + noise
        ).clip(
            lower=X_train[col].min(),
            upper=X_train[col].max()
        )

scenarios["Noise"] = (
    X_noise, y_val.copy()
)

age_mask = X_val["age"] >= 65

X_shift = X_val.loc[age_mask].copy()
y_shift = y_val.loc[age_mask].copy()

scenarios["Distribution Shift"] = (
    X_shift, y_shift
)

print("\nScenario Information:")

for name, (X, y) in scenarios.items():

    print(
        name,
        "| Samples:", len(X),
        "| Positive rate:",
        round(y.mean() * 100, 2), "%"
    )

processed_scenarios = {}

for name, (X, y) in scenarios.items():

    processed_scenarios[name] = (
        preprocessor.transform(X), y
    )

results = []

for model_name, (model, threshold) in models.items():

    print(f"\nTraining {model_name}...", flush=True)

    model.fit(X_train_p, y_train)

    for scenario, (X, y) in processed_scenarios.items():

        probabilities = model.predict_proba(X)[:, 1]

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y, predictions, labels=[0, 1]
        ).ravel()

        cost = 5 * fn + fp

        auc = (
            roc_auc_score(y, probabilities)
            if y.nunique() == 2
            else np.nan
        )

        result = {
            "Model": model_name,
            "Scenario": scenario,
            "Samples": len(y),
            "Positive_Rate": y.mean(),
            "Threshold": threshold,
            "Accuracy": accuracy_score(
                y, predictions
            ),
            "Precision": precision_score(
                y, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y, predictions, zero_division=0
            ),
            "F1": f1_score(
                y, predictions, zero_division=0
            ),
            "ROC-AUC": auc,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "Cost": cost,
            "Cost_per_Sample": cost / len(y)
        }

        results.append(result)

        print(f"\nScenario: {scenario}")
        print(pd.Series(result).to_string())

results_df = pd.DataFrame(results)

# Calculate performance drop
for metric in ["ROC-AUC", "F1", "Recall"]:

    clean_scores = (
        results_df[
            results_df["Scenario"] == "Clean Data"
        ].set_index("Model")[metric]
    )

    results_df[f"{metric}_Drop"] = (
        results_df["Model"].map(clean_scores)
        - results_df[metric]
    )

results_df.to_csv(
    "results/exp5_robustness_results.csv",
    index=False
)

auc_table = results_df.pivot(
    index="Scenario",
    columns="Model",
    values="ROC-AUC"
).reindex(list(scenarios.keys()))

auc_table.plot(
    kind="bar",
    figsize=(10, 6),
    rot=15
)

plt.ylabel("ROC-AUC")
plt.title("Robustness Testing - ROC-AUC")
plt.ylim(0, 1)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/exp5_robustness_auc.png",
    dpi=150
)

plt.close()


f1_table = results_df.pivot(
    index="Scenario",
    columns="Model",
    values="F1"
).reindex(list(scenarios.keys()))

f1_table.plot(
    kind="bar",
    figsize=(10, 6),
    rot=15
)

plt.ylabel("F1 Score")
plt.title("Robustness Testing - F1 Score")
plt.ylim(0, 1)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/exp5_robustness_f1.png",
    dpi=150
)

plt.close()

print("\nRobustness Summary:")

print(
    results_df[
        [
            "Model",
            "Scenario",
            "Accuracy",
            "Recall",
            "F1",
            "ROC-AUC",
            "ROC-AUC_Drop",
            "Cost_per_Sample"
        ]
    ].round(4).to_string(index=False)
)

print("\nExperiment 5 completed successfully.")