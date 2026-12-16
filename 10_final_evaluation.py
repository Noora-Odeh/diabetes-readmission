
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    average_precision_score
)

from common import (
    load_train_test,
    to_xy,
    feature_columns,
    build_preprocessor,
    SEED
)

os.makedirs("results", exist_ok=True)

# Final settings selected using validation data
THRESHOLD = 0.14
FN_COST = 5
FP_COST = 1

# Load full training set and untouched test set
train, test = load_train_test()

X_train, y_train = to_xy(train)
X_test, y_test = to_xy(test)

numeric, categorical = feature_columns(train)

# Verify no patient leakage
shared = (
    set(train["patient_nbr"])
    & set(test["patient_nbr"])
)

assert len(shared) == 0, "Patient leakage detected!"

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Shared patients:", len(shared))

# Final preprocessing and model pipeline
pipeline = Pipeline([
    (
        "preprocessor",
        build_preprocessor(
            numeric,
            categorical,
            scale=True
        )
    ),
    (
        "model",
        RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=SEED,
            n_jobs=-1
        )
    )
])

# Train on the full training set
print("\nTraining final Random Forest...", flush=True)

pipeline.fit(X_train, y_train)

# Final test predictions
probabilities = pipeline.predict_proba(X_test)[:, 1]

predictions = (
    probabilities >= THRESHOLD
).astype(int)

# Confusion matrix
tn, fp, fn, tp = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
).ravel()

# Final evaluation metrics
metrics = {
    "Model": "Random Forest",
    "Threshold": THRESHOLD,
    "Training_Samples": len(X_train),
    "Testing_Samples": len(X_test),
    "Accuracy": accuracy_score(
        y_test, predictions
    ),
    "Precision": precision_score(
        y_test, predictions, zero_division=0
    ),
    "Recall": recall_score(
        y_test, predictions, zero_division=0
    ),
    "F1": f1_score(
        y_test, predictions, zero_division=0
    ),
    "ROC-AUC": roc_auc_score(
        y_test, probabilities
    ),
    "Average_Precision": average_precision_score(
        y_test, probabilities
    ),
    "Specificity": tn / (tn + fp),
    "TN": tn,
    "FP": fp,
    "FN": fn,
    "TP": tp,
    "Cost": FN_COST * fn + FP_COST * fp,
    "Cost_per_Sample": (
        FN_COST * fn + FP_COST * fp
    ) / len(y_test)
}

print("\nFinal Test Results:")
print(pd.Series(metrics).to_string())

pd.DataFrame([metrics]).to_csv(
    "results/final_test_metrics.csv",
    index=False
)

# Classification report
report = classification_report(
    y_test,
    predictions,
    target_names=[
        "Not readmitted within 30 days",
        "Readmitted within 30 days"
    ],
    zero_division=0
)

print("\nClassification Report:")
print(report)

with open(
    "results/final_classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

# Confusion matrix plot
fig, ax = plt.subplots(figsize=(6, 5))

display = ConfusionMatrixDisplay(
    confusion_matrix=np.array([
        [tn, fp],
        [fn, tp]
    ]),
    display_labels=[0, 1]
)

display.plot(
    ax=ax,
    cmap="Blues",
    colorbar=False
)

ax.set_title(
    "Final Test Confusion Matrix\n"
    f"Random Forest - Threshold {THRESHOLD}"
)

plt.tight_layout()

plt.savefig(
    "results/final_confusion_matrix.png",
    dpi=150
)

plt.close()

# Final ROC curve
fpr, tpr, _ = roc_curve(
    y_test, probabilities
)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"Random Forest (AUC={metrics['ROC-AUC']:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    "--",
    color="gray",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Final Test ROC Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/final_roc_curve.png",
    dpi=150
)

plt.close()

# Error analysis
analysis = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": predictions,
    "Probability": probabilities,
    "Age": X_test["age"].to_numpy()
})

analysis["Outcome"] = np.select(
    [
        (analysis["Actual"] == 0)
        & (analysis["Predicted"] == 0),

        (analysis["Actual"] == 0)
        & (analysis["Predicted"] == 1),

        (analysis["Actual"] == 1)
        & (analysis["Predicted"] == 0),

        (analysis["Actual"] == 1)
        & (analysis["Predicted"] == 1)
    ],
    ["TN", "FP", "FN", "TP"],
    default="Unknown"
)

error_summary = analysis.groupby(
    "Outcome"
).agg(
    Count=("Actual", "size"),
    Mean_Age=("Age", "mean"),
    Mean_Probability=("Probability", "mean")
)

print("\nError Analysis:")
print(error_summary.round(4))

error_summary.to_csv(
    "results/final_error_analysis.csv"
)

# Save final trained pipeline
joblib.dump(
    pipeline,
    "results/final_model.joblib",
    compress=3
)

# Save model configuration for Streamlit
metadata = {
    "model": "Random Forest",
    "threshold": THRESHOLD,
    "n_estimators": 100,
    "max_depth": 10,
    "random_state": SEED,
    "features": list(X_train.columns),
    "numeric_features": numeric,
    "categorical_features": categorical,
    "target": "Readmitted within 30 days"
}

with open(
    "results/final_model_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metadata, file, indent=4)

print("\nFinal model saved successfully.")
print("Final evaluation completed successfully.")
