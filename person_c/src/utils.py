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
    "cmc": os.path.join(HERE, "..", "data", "cmc.csv"),
}


def load_data(name):
    with open(FILES[name]) as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]

    target = header.index("Diagnosis" if "Diagnosis" in header else "label")
    labels = [r[target] for r in rows]
    classes = sorted(set(labels))
    y = np.array([classes.index(v) for v in labels])

    # attr11 in credit is named _cat but it's a count (0-67). the assignment says
    # credit has 6 numerical + 9 categorical attributes, so it's numerical
    cat = [i for i, h in enumerate(header) if h.endswith("_cat") and h != "attr11_cat"]
    num = [i for i in range(len(header)) if i != target and i not in cat]

    X_num = np.array([[float(r[i]) for i in num] for r in rows])
    X_cat = np.array([[r[i] for i in cat] for r in rows]).reshape(len(rows), len(cat))
    return X_num, X_cat, y


def stratified_folds(y, k=10, seed=589):
    # shuffle each class and split it into k parts, fold i gets part i of every
    # class. same folds as person_a's stratified_folds
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for i, part in enumerate(np.array_split(idx, k)):
            folds[i] += list(part)
    return [np.array(f) for f in folds]


def scale(train, test, method):
    # stats come from the training folds only
    if method == "minmax":
        lo = train.min(axis=0)
        rng = train.max(axis=0) - lo
        rng[rng == 0] = 1
        return (train - lo) / rng, (test - lo) / rng
    if method == "zscore":
        mean = train.mean(axis=0)
        std = train.std(axis=0)
        std[std == 0] = 1
        return (train - mean) / std, (test - mean) / std
    return train, test


def one_hot(train, test):
    # categories from the training folds only, unseen values in test -> all 0
    train_cols, test_cols = [], []
    for j in range(train.shape[1]):
        for value in sorted(set(train[:, j])):
            train_cols.append(train[:, j] == value)
            test_cols.append(test[:, j] == value)
    if not train_cols:
        return np.zeros((len(train), 0)), np.zeros((len(test), 0))
    return np.array(train_cols, dtype=float).T, np.array(test_cols, dtype=float).T


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def macro_f1(y_true, y_pred):
    f1s = []
    for c in np.unique(y_true):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        precision = tp / (tp + fp) if tp + fp > 0 else 0
        recall = tp / (tp + fn) if tp + fn > 0 else 0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall > 0 else 0)
    return np.mean(f1s)
