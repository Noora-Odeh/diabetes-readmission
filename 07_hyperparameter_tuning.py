
import os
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
    roc_auc_score
)

from common import (
    load_train_val,
    to_xy,
    feature_columns,
    build_preprocessor,
    SEED
)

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

results = []

def evaluate(name, parameter, value, model):

    print(f"\nTraining {name}: {parameter}={value}",
          flush=True)

    model.fit(X_train_p, y_train)

    train_prob = model.predict_proba(X_train_p)[:, 1]
    val_prob = model.predict_proba(X_val_p)[:, 1]
    val_pred = model.predict(X_val_p)

    result = {
        "Model": name,
        "Parameter": parameter,
        "Value": str(value),
        "Train_ROC_AUC": roc_auc_score(y_train, train_prob),
        "Val_ROC_AUC": roc_auc_score(y_val, val_prob),
        "Accuracy": accuracy_score(y_val, val_pred),
        "Precision": precision_score(
            y_val, val_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_val, val_pred, zero_division=0
        ),
        "F1": f1_score(
            y_val, val_pred, zero_division=0
        )
    }

    results.append(result)

    print(pd.Series(result).to_string())

    return result


depths = [2, 4, 6, 8, 12, 20, None]

tree_results = []

for depth in depths:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=SEED
    )

    result = evaluate(
        "Decision Tree", "max_depth", depth, model
    )

    tree_results.append(result)


plt.figure(figsize=(8, 5))

labels = [str(d) for d in depths]

plt.plot(
    labels,
    [r["Train_ROC_AUC"] for r in tree_results],
    marker="o",
    label="Training ROC-AUC"
)

plt.plot(
    labels,
    [r["Val_ROC_AUC"] for r in tree_results],
    marker="o",
    label="Validation ROC-AUC"
)

plt.xlabel("Maximum Tree Depth")
plt.ylabel("ROC-AUC")
plt.title("Decision Tree: Underfitting and Overfitting")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/exp3_under_overfitting.png",
    dpi=150
)

plt.close()


for depth in [5, 10, 20, None]:

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=depth,
        random_state=SEED,
        n_jobs=-1
    )

    evaluate(
        "Random Forest", "max_depth", depth, model
    )


for c in [0.01, 0.1, 1, 10]:

    model = LogisticRegression(
        C=c,
        max_iter=1000,
        random_state=SEED
    )

    evaluate(
        "Logistic Regression", "C", c, model
    )


results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/exp3_tuning_results.csv",
    index=False
)

best = results_df.loc[
    results_df.groupby("Model")["Val_ROC_AUC"].idxmax()
]

print("\nBest Configuration for Each Model:")
print(best.round(4).to_string(index=False))

best.to_csv(
    "results/exp3_best_models.csv",
    index=False
)

print("\nExperiment 3 completed successfully.")
