"""K-Nearest Neighbors implemented from scratch with NumPy."""

import numpy as np


def euclidean_distances(x, X):
    """Distance from one point x to every row of X."""
    return np.sqrt(((X - x) ** 2).sum(axis=1))


def knn_predict_proba(X_train, y_train, X_query, k):
    """Share of positive labels among the k nearest training points."""
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    probs = []
    for x in np.asarray(X_query, dtype=float):
        d = euclidean_distances(x, X_train)
        nearest = np.argsort(d)[:k]
        probs.append(y_train[nearest].mean())
    return np.array(probs)


def knn_predict(X_train, y_train, X_query, k):
    # ties (prob exactly 0.5) go to class 0, like scikit-learn
    return (knn_predict_proba(X_train, y_train, X_query, k) > 0.5).astype(int)


if __name__ == "__main__":
    # Small example that can be traced by hand
    X_toy = np.array([[1, 2], [4, 6], [0, 0]])
    y_toy = np.array([1, 0, 1])
    x_new = np.array([1, 1])

    d = euclidean_distances(x_new, X_toy)
    print("Distances:", d.round(3))
    print("Sorted order:", np.argsort(d))
    for k in [1, 2, 3]:
        p = knn_predict_proba(X_toy, y_toy, [x_new], k)[0]
        print(f"k={k}: probability={p:.3f}, prediction={int(p > 0.5)}")