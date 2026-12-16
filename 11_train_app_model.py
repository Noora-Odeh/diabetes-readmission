"""Train the final model (chosen in Experiments 3-4) on the full training set and save it for the app."""

import os

import joblib
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from common import SEED, build_preprocessor, feature_columns, load_train_test, to_xy

# Final choices from the validation experiments (see 07_hyperparameter_tuning.py and 08_roc_threshold.py)
THRESHOLD = 0.14
MAX_DEPTH = 10

os.makedirs("app", exist_ok=True)

train, _ = load_train_test()          # the test set is NOT used here
X_train, y_train = to_xy(train)
numeric, categorical = feature_columns(train)

model = Pipeline([
    ("prep", build_preprocessor(numeric, categorical, scale=True)),
    ("model", RandomForestClassifier(n_estimators=100, max_depth=MAX_DEPTH,
                                     random_state=SEED, n_jobs=-1)),
]).fit(X_train, y_train)

# Default values for the fields the app does not ask for
defaults = {c: float(X_train[c].median()) for c in numeric}
defaults.update({c: X_train[c].mode()[0] for c in categorical})

joblib.dump({"model": model, "threshold": THRESHOLD, "model_name": "Random Forest",
             "defaults": defaults, "numeric_cols": numeric, "categorical_cols": categorical},
            "app/model.joblib", compress=3)

print("Saved: app/model.joblib  (Random Forest, threshold =", THRESHOLD, ")")
print("scikit-learn version:", sklearn.__version__)
