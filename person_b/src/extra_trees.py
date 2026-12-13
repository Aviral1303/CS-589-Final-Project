# EC4 - Extra Trees (extremely randomized trees, Geurts et al. 2006), a variant
# of the Random Forest. Two things change:
#   1. a numerical split does not use the mean as threshold. the threshold is
#      drawn uniformly at random between the smallest and largest value the
#      attribute takes in the node. the tree still picks the best of the m
#      candidate attributes by Information Gain.
#   2. no bootstrap: every tree is trained on the whole training set, the
#      random thresholds are what make the trees different.
# Categorical attributes are split as before (one branch per value).

import numpy as np

from decision_tree import build_tree, gain_at_threshold
from random_forest import RandomForest


def random_split(values, y, rng):
    lo, hi = values.min(), values.max()
    threshold = rng.uniform(lo, hi)
    return gain_at_threshold(values, y, threshold), threshold


# same arguments as build_forest, plus m (None = sqrt of the number of attributes)
def build_extra_trees(X, y, is_numerical, ntree, rng, minimum_size_for_split=1,
                      maximum_depth=None, m=None):
    attributes = list(range(X.shape[1]))
    if m is None:
        m = int(round(np.sqrt(len(attributes))))
    return [build_tree(X, y, attributes, is_numerical, rng, minimum_size_for_split,
                       maximum_depth, m, numerical_split=random_split)
            for _ in range(ntree)]


def train_model(X_train, y_train, params, n_classes, seed=0):
    forest = build_extra_trees(X_train, y_train, [True] * X_train.shape[1], params["ntree"],
                               np.random.default_rng(seed), params.get("min_size", 1),
                               params.get("max_depth"), params.get("m"))
    return RandomForest(forest, n_classes)
