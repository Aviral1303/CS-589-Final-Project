# k-NN from my HW1 (Q1). Same idea as before: euclidean distance to every
# training point, sort, take the k closest and do a majority vote.
# Changes for the final project:
#   - the vote used to be "1 if more 1s than 0s else 0", which only works for
#     binary 0/1 labels. digits has 10 classes and cmc has 3, so now it counts
#     every class. ties go to the tied class that has the closest neighbor.
#   - neighbor_labels() sorts once and keeps the 51 closest, so every k can be
#     tested without recomputing all the distances.
#   - train_model() / KNN.predict() for Person A's ensemble.

import numpy as np


def distances(point, X_train):
    return np.sqrt(np.sum((point - X_train) ** 2, axis=1))


def vote(labels):
    # labels are ordered closest -> farthest
    classes, counts = np.unique(labels, return_counts=True)
    tied = classes[counts == counts.max()]
    if len(tied) == 1:
        return tied[0]
    for label in labels:
        if label in tied:
            return label


def classify(point, k, X_train, y_train):
    # stable sort -> points at the same distance stay in training-set order
    indices = np.argsort(distances(point, X_train), kind="stable")[:k]
    return vote(y_train[indices])


def predict(X, X_train, y_train, k):
    return np.array([classify(point, k, X_train, y_train) for point in X])


def test(x_data, y_data, X_train, y_train, k):
    predictions = predict(x_data, X_train, y_train, k)
    return np.mean(predictions == y_data)


def neighbor_labels(X, X_train, y_train, max_k):
    out = np.empty((len(X), max_k), dtype=y_train.dtype)
    for i, point in enumerate(X):
        indices = np.argsort(distances(point, X_train), kind="stable")[:max_k]
        out[i] = y_train[indices]
    return out


def predict_from_neighbors(neighbors, k):
    return np.array([vote(row[:k]) for row in neighbors])


class KNN:

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y)
        return self

    def predict(self, X):
        return predict(np.asarray(X, dtype=float), self.X_train, self.y_train, self.k)


def train_model(X_train, y_train, params, n_classes=None, seed=0):
    # same signature as the NN and RF so the ensemble can call all three the
    # same way. k-NN has no randomness so seed/n_classes aren't needed
    return KNN(params["k"]).fit(X_train, y_train)
