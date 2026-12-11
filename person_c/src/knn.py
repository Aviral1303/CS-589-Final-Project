# k-NN from my HW1 (Q1). The vote used to be "1 if more 1s than 0s else 0",
# which only works for 0/1 labels, so now it counts every class (digits has 10,
# cmc has 3). Ties go to the tied class with the closest neighbor.

import numpy as np


def distances(point, X_train):
    return np.sqrt(np.sum((point - X_train) ** 2, axis=1))


def vote(labels):
    # labels are sorted from closest to farthest
    classes, counts = np.unique(labels, return_counts=True)
    tied = classes[counts == counts.max()]
    for label in labels:
        if label in tied:
            return label


def classify(point, k, X_train, y_train):
    # stable sort so points at the same distance stay in training-set order
    indices = np.argsort(distances(point, X_train), kind="stable")[:k]
    return vote(y_train[indices])


def neighbor_labels(X, X_train, y_train, max_k):
    # labels of the max_k closest training points for each row of X.
    # sorting once and slicing is a lot faster than calling classify for every k
    out = np.empty((len(X), max_k), dtype=y_train.dtype)
    for i, point in enumerate(X):
        out[i] = y_train[np.argsort(distances(point, X_train), kind="stable")[:max_k]]
    return out


class KNN:

    def __init__(self, k):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
        return self

    def predict(self, X):
        return np.array([classify(point, self.k, self.X_train, self.y_train) for point in X])


def train_model(X_train, y_train, params, n_classes=None, seed=0):
    # same signature as the NN and RF for the ensemble
    return KNN(params["k"]).fit(X_train, y_train)
