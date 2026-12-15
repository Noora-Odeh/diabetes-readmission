"""Verify the from-scratch KNN against scikit-learn on the same inputs."""

import os
import time

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from common import SEED, build_preprocessor, feature_columns, load_train_val, to_xy
from knn_scratch import knn_predict_proba

os.makedirs("results", exist_ok=True)

sub, val = load_train_val()
X_tr, y_tr = to_xy(sub)
X_val, y_val = to_xy(val)

numeric, categorical = feature_columns(sub)
prep = build_preprocessor(numeric, categorical, scale=True)
X_tr_ready = prep.fit_transform(X_tr)      # learned on sub-train only
X_val_ready = prep.transform(X_val)        # same numbers applied to validation

rng = np.random.default_rng(SEED)
small_tr = rng.choice(len(X_tr_ready), 5000, replace=False)
small_val = rng.choice(len(X_val_ready), 500, replace=False)
Xs_tr, ys_tr = X_tr_ready[small_tr], y_tr.values[small_tr]
Xs_val = X_val_ready[small_val]

print("Small train:", Xs_tr.shape, " Small validation:", Xs_val.shape)

rows = []
for k in [1, 5, 15, 51]:
    start = time.time()
    my_proba = knn_predict_proba(Xs_tr, ys_tr, Xs_val, k)
    my_time = time.time() - start
    my_pred = (my_proba > 0.5).astype(int)

    start = time.time()
    sk = KNeighborsClassifier(n_neighbors=k, algorithm="brute").fit(Xs_tr, ys_tr)
    sk_proba = sk.predict_proba(Xs_val)[:, 1]
    sk_pred = sk.predict(Xs_val)
    sk_time = time.time() - start

    rows.append({
        "k": k,
        "matching_predictions": f"{(my_pred == sk_pred).sum()}/{len(my_pred)}",
        "max_prob_difference": float(np.abs(my_proba - sk_proba).max()),
        "time_ours_s": round(my_time, 2),
        "time_sklearn_s": round(sk_time, 2),
    })
    print(rows[-1])

pd.DataFrame(rows).to_csv("results/knn_verification.csv", index=False)
print("Saved: results/knn_verification.csv")