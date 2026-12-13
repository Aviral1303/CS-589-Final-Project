# Random Forest from my HW3 (random_forest.py), built on decision_tree.py.

import numpy as np

from decision_tree import build_tree, predict_tree


# bootstrap: sample n instances with replacement from the training set
def bootstrap(X, y, rng):
    idx = rng.integers(0, len(y), len(y))
    return X[idx], y[idx]


# train ntree trees, each one on its own bootstrap sample.
# every split only looks at m ~ sqrt(number of attributes) random attributes
def build_forest(X, y, is_numerical, ntree, rng, minimum_size_for_split=1, maximum_depth=None):
    attributes = list(range(X.shape[1]))
    m = int(round(np.sqrt(len(attributes))))

    forest = []
    for _ in range(ntree):
        X_boot, y_boot = bootstrap(X, y, rng)
        forest.append(build_tree(X_boot, y_boot, attributes, is_numerical, rng,
                                 minimum_size_for_split, maximum_depth, m))
    return forest


# one row per tree, one column per instance
def tree_votes(forest, X):
    return np.array([[predict_tree(tree, x) for x in X] for tree in forest])


# majority voting: the most common label wins (ties go to the smaller label)
def majority_vote(votes, n_classes):
    counts = np.array([np.sum(votes == c, axis=0) for c in range(n_classes)])
    return np.argmax(counts, axis=0)


class RandomForest:

    def __init__(self, forest, n_classes):
        self.forest = forest
        self.n_classes = n_classes

    def predict(self, X):
        return majority_vote(tree_votes(self.forest, X), self.n_classes)


def train_model(X_train, y_train, params, n_classes, seed=0):
    # interface for the EC3 ensemble. X is already one-hot encoded and scaled
    # there, so every column is treated as numerical
    forest = build_forest(X_train, y_train, [True] * X_train.shape[1], params["ntree"],
                          np.random.default_rng(seed),
                          params.get("min_size", 1), params.get("max_depth"))
    return RandomForest(forest, n_classes)
