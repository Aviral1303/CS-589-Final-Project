# Decision tree from my HW3 (decision_tree.py), ID3-style with Information Gain.
# Changes for the project: X is a float array instead of strings (categorical
# values are stored as integer codes), labels are ints 0..C-1, the random
# numbers come from an rng that is passed in, attributes that are constant in a
# node are skipped, and the numerical split rule is a parameter so Extra Trees
# (EC4) can swap in its own.

import numpy as np


def entropy(y):
    counts = np.bincount(y)
    p = counts[counts > 0] / len(y)
    return -np.sum(p * np.log2(p))


# gain of splitting a numerical attribute in two at the given threshold
def gain_at_threshold(values, y, threshold):
    left = values <= threshold
    n_left = np.sum(left)
    if n_left == 0 or n_left == len(y):
        return 0.0
    after = (n_left * entropy(y[left]) + (len(y) - n_left) * entropy(y[~left])) / len(y)
    return entropy(y) - after


# categorical attribute: one group per value
def info_gain(values, y):
    after = 0.0
    for v in np.unique(values):
        mask = values == v
        after += np.sum(mask) / len(y) * entropy(y[mask])
    return entropy(y) - after


# numerical attribute: split in two using the average value as threshold.
# returns the gain and the threshold (rng is unused here, Extra Trees needs it)
def mean_split(values, y, rng):
    threshold = np.mean(values)
    return gain_at_threshold(values, y, threshold), threshold


def majority_class(y):
    return int(np.argmax(np.bincount(y)))


# is_numerical[attr] tells us how to split attribute attr
# stopping criteria: minimum_size_for_split and maximum_depth
# m: number of randomly chosen attributes considered at each split
def build_tree(X, y, attributes, is_numerical, rng, minimum_size_for_split=1,
               maximum_depth=None, m=None, numerical_split=mean_split, depth=0):

    # all examples have the same label -> leaf
    if len(np.unique(y)) == 1:
        return int(y[0])

    # an attribute with a single value in this node can't split it, so drop it.
    # (in HW3 such attributes could still be drawn as candidates, and when all m
    # of them were like that the node became a leaf too early)
    attributes = [a for a in attributes if X[0, a] != X[-1, a] or np.ptp(X[:, a]) > 0]
    if len(attributes) == 0:
        return majority_class(y)

    # stopping criteria: too few instances or branch is too deep
    if len(y) < minimum_size_for_split:
        return majority_class(y)
    if maximum_depth is not None and depth >= maximum_depth:
        return majority_class(y)

    # only look at m attributes picked at random from the available ones
    if m is not None and m < len(attributes):
        candidates = [int(a) for a in rng.choice(attributes, m, replace=False)]
    else:
        candidates = attributes

    gains = []
    thresholds = []
    for attr in candidates:
        if is_numerical[attr]:
            gain, threshold = numerical_split(X[:, attr], y, rng)
        else:
            gain, threshold = info_gain(X[:, attr], y), None
        gains.append(gain)
        thresholds.append(threshold)

    best = int(np.argmax(gains))
    best_attr = candidates[best]
    best_threshold = thresholds[best]

    # if no split helps at all, stop here
    if gains[best] <= 0:
        return majority_class(y)

    tree = {"attribute": best_attr, "threshold": best_threshold,
            "majority": majority_class(y), "children": {}}

    if is_numerical[best_attr]:
        # two branches, and the attribute can be split again lower down
        left = X[:, best_attr] <= best_threshold
        masks = {"<=": left, ">": ~left}
        remaining = attributes
    else:
        # one branch per value, and the attribute is used up
        masks = {v: X[:, best_attr] == v for v in np.unique(X[:, best_attr])}
        remaining = [a for a in attributes if a != best_attr]

    for branch, mask in masks.items():
        tree["children"][branch] = build_tree(X[mask], y[mask], remaining, is_numerical, rng,
                                              minimum_size_for_split, maximum_depth, m,
                                              numerical_split, depth + 1)
    return tree


def predict_tree(tree, x):
    while isinstance(tree, dict):
        value = x[tree["attribute"]]
        if tree["threshold"] is not None:
            tree = tree["children"]["<=" if value <= tree["threshold"] else ">"]
        elif value in tree["children"]:
            tree = tree["children"][value]
        else:
            # value that never showed up in this branch during training
            return tree["majority"]
    return tree
