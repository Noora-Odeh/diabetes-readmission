
import os
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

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

models = {
    "Baseline": DummyClassifier(
        strategy="most_frequent"
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5,
        n_jobs=-1
    ),

    "Naive Bayes": GaussianNB(),

    "Decision Tree": DecisionTreeClassifier(
        random_state=SEED
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=SEED,
        n_jobs=-1
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=SEED
    )
}

results = []

for name, model in models.items():

    print(f"\nTraining {name}...", flush=True)

    if name == "Baseline":
        pipeline = model
    else:
        preprocessor = build_preprocessor(
            numeric,
            categorical,
            scale=name in ["KNN", "Logistic Regression"]
        )

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_val)
    y_prob = pipeline.predict_proba(X_val)[:, 1]

    result = {
        "Model": name,
        "Accuracy": accuracy_score(y_val, y_pred),
        "Precision": precision_score(
            y_val, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_val, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y_val, y_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_val, y_prob)
    }

    results.append(result)

    print(pd.Series(result).to_string())

results_df = pd.DataFrame(results)

print("\nModel Comparison:")
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\nSaved: results/model_comparison.csv")
