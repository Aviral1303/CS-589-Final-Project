# loading the datasets, stratified folds and the metrics

import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SUPPORT = os.path.join(HERE, "..", "..", "Final_Project_CMPSCI_589_Fall2026_Supporting_Files")

FILES = {
    "digits": os.path.join(SUPPORT, "digits.csv"),
    "parkinsons": os.path.join(SUPPORT, "parkinsons.csv"),
    "rice": os.path.join(SUPPORT, "rice.csv"),
    "credit": os.path.join(SUPPORT, "credit_approval.csv"),
    "cmc": os.path.join(HERE, "..", "..", "person_c", "data", "cmc.csv"),   # EC2, Soham's file
}


def load_dataset(name):
    # the trees split categorical attributes by value, so there is no one-hot
    # encoding here: each categorical value is just replaced by an integer code.
    # no scaling either, a tree only compares values of one attribute at a time
    with open(FILES[name]) as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]

    target = header.index("Diagnosis" if "Diagnosis" in header else "label")
    labels = [r[target] for r in rows]
    classes = sorted(set(labels))
    y = np.array([classes.index(v) for v in labels])

    columns, is_numerical = [], []
    for i, col in enumerate(header):
        if i == target:
            continue
        values = [r[i] for r in rows]
        # attr11 in credit is named _cat but it's a count (0-67). the assignment
        # says 6 numerical + 9 categorical, so it's numerical (same as the NN and k-NN)
        if col.endswith("_cat") and col != "attr11_cat":
            codes = sorted(set(values))
            columns.append([codes.index(v) for v in values])
            is_numerical.append(False)
        else:
            columns.append([float(v) for v in values])
            is_numerical.append(True)
    return np.array(columns, dtype=float).T, y, is_numerical


def stratified_folds(y, k=10, seed=589):
    # shuffle each class and split it into k parts, fold i gets part i of every
    # class. same folds as person_a and person_c
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for i, part in enumerate(np.array_split(idx, k)):
            folds[i] += list(part)
    return [np.array(f) for f in folds]


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def macro_f1(y_true, y_pred):
    # F1 of every class, then the plain average
    f1s = []
    for c in np.unique(y_true):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        precision = tp / (tp + fp) if tp + fp > 0 else 0
        recall = tp / (tp + fn) if tp + fn > 0 else 0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall > 0 else 0)
    return np.mean(f1s)
