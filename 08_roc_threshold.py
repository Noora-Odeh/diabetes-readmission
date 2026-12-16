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
    roc_curve,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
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

train, val = load_train_val()

X_train, y_train = to_xy(train)
X_val, y_val = to_xy(val)

numeric, categorical = feature_columns(train)

preprocessor = build_preprocessor(
    numeric, categorical, scale=True
)

X_train_p = preprocessor.fit_transform(X_train)
X_val_p = preprocessor.transform(X_val)

models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=6,
        random_state=SEED
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=SEED,
        n_jobs=-1
    ),

    "Logistic Regression": LogisticRegression(
        C=0.1,
        max_iter=1000,
        random_state=SEED
    )
}

FN_COST = 5
FP_COST = 1

thresholds = np.unique(
    np.append(np.arange(0.0, 1.0, 0.01), 1.01)
)

all_results = []
best_results = []
comparison = []

plt.figure(figsize=(8, 6))

for name, model in models.items():

    print(f"\nTraining {name}...", flush=True)

    model.fit(X_train_p, y_train)

    probabilities = model.predict_proba(X_val_p)[:, 1]

    auc = roc_auc_score(y_val, probabilities)

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_val, probabilities)

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC={auc:.4f})"
    )

    model_results = []

    def evaluate_threshold(threshold):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, predictions, labels=[0, 1]
        ).ravel()

        cost = FN_COST * fn + FP_COST * fp

        return {
            "Model": name,
            "Threshold": round(float(threshold), 2),
            "Accuracy": accuracy_score(
                y_val, predictions
            ),
            "Precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "F1": f1_score(
                y_val, predictions, zero_division=0
            ),
            "ROC-AUC": auc,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "Cost": cost
        }

    for threshold in thresholds:

        result = evaluate_threshold(threshold)

        model_results.append(result)
        all_results.append(result)

    best = min(
        model_results,
        key=lambda r: (r["Cost"], -r["Recall"])
    )

    best_results.append(best)

    default = evaluate_threshold(0.5)

    comparison.append({
        **default,
        "Type": "Default"
    })

    comparison.append({
        **best,
        "Type": "Optimized"
    })

    print("\nDefault threshold:")
    print(pd.Series(default).to_string())

    print("\nBest threshold:")
    print(pd.Series(best).to_string())

plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    color="gray",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Tuned Models")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("results/exp4_roc_curves.png", dpi=150)
plt.close()

fig, axes = plt.subplots(3, 2, figsize=(10, 12))

for i, name in enumerate(models):

    rows = [
        r for r in comparison
        if r["Model"] == name
    ]

    for j, row in enumerate(rows):

        matrix = np.array([
            [row["TN"], row["FP"]],
            [row["FN"], row["TP"]]
        ])

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=[0, 1]
        )

        display.plot(
            ax=axes[i, j],
            cmap="Blues",
            colorbar=False
        )

        axes[i, j].set_title(
            f"{name}\n"
            f"{row['Type']} threshold = "
            f"{row['Threshold']:.2f}"
        )

plt.tight_layout()

plt.savefig(
    "results/exp4_confusion_matrices.png",
    dpi=150
)

plt.close()

results_df = pd.DataFrame(all_results)

plt.figure(figsize=(8, 5))

for name in models:

    subset = results_df[
        results_df["Model"] == name
    ]

    plt.plot(
        subset["Threshold"],
        subset["Cost"],
        label=name
    )

plt.xlabel("Classification Threshold")
plt.ylabel("Total Error Cost")
plt.title("Threshold vs Classification Cost")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/exp4_threshold_cost.png",
    dpi=150
)

plt.close()

results_df.to_csv(
    "results/exp4_all_thresholds.csv",
    index=False
)

best_df = pd.DataFrame(best_results)

best_df.to_csv(
    "results/exp4_best_thresholds.csv",
    index=False
)

pd.DataFrame(comparison).to_csv(
    "results/exp4_threshold_comparison.csv",
    index=False
)

print("\nBest Thresholds Summary:")
print(best_df.round(4).to_string(index=False))

print("\nExperiment 4 completed successfully.")