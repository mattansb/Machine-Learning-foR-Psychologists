import numpy as np
from sklearn.metrics import silhouette_score


def sse_within_oos_score(estimator, X, y=None):
    Z = estimator["preprocessor"].transform(X)
    # KMeans.score() returns the *negative* total within-cluster sum of squares
    return -estimator["kmeans"].score(Z)


def silhouette_oos_score(estimator, X, y=None):
    Z = estimator["preprocessor"].transform(X)
    labels = estimator["kmeans"].predict(Z)
    if len(np.unique(labels)) < 2:
        return np.nan  # silhouette is undefined for k = 1
    return silhouette_score(Z, labels)
