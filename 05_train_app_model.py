"""Train the model used by the Streamlit app on the full training set and save it."""

import os
import warnings

import joblib
import sklearn
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from common import build_preprocessor, feature_columns, load_train_test, to_xy

warnings.filterwarnings("ignore", message="Features .* are constant")
warnings.filterwarnings("ignore", message="invalid value encountered in divide")
warnings.filterwarnings("ignore", message="Unknown solver options")

os.makedirs("app", exist_ok=True)

train, _ = load_train_test()          # the test set is NOT used here
X_train, y_train = to_xy(train)
numeric, categorical = feature_columns(train)

# Temporary model (best in Experiment 2); will be replaced by the final chosen model
model = Pipeline([
    ("prep", build_preprocessor(numeric, categorical, scale=True)),
    ("select", SelectKBest(f_classif, k=30)),
    ("model", LogisticRegression(max_iter=1000)),
]).fit(X_train, y_train)

# Default values for the fields the app does not ask for
defaults = {c: float(X_train[c].median()) for c in numeric}
defaults.update({c: X_train[c].mode()[0] for c in categorical})

joblib.dump({"model": model, "defaults": defaults,
             "numeric_cols": numeric, "categorical_cols": categorical}, "app/model.joblib")

print("Saved: app/model.joblib")
print("scikit-learn version:", sklearn.__version__)