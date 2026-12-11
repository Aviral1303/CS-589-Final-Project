# loading the datasets, stratified folds, scaling/one-hot, accuracy and F1

import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SUPPORT = os.path.join(HERE, "..", "..", "Final_Project_CMPSCI_589_Fall2026_Supporting_Files")

DATASETS = {
    "digits": os.path.join(SUPPORT, "digits.csv"),
    "parkinsons": os.path.join(SUPPORT, "parkinsons.csv"),
    "rice": os.path.join(SUPPORT, "rice.csv"),
    "credit": os.path.join(SUPPORT, "credit_approval.csv"),
    "cmc": os.path.join(HERE, "..", "data", "cmc.csv"),
}

# attr11 in credit is called _cat in the csv but it's an integer count (0-67).
# the assignment says credit has 6 numerical + 9 categorical features, which
# only works out if attr11 is numerical, so treat it that way
FORCE_NUMERIC = {"attr11_cat"}


def is_categorical(col):
    return col.endswith("_cat") and col not in FORCE_NUMERIC


def load_data(name):
    with open(DATASETS[name]) as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [[v.strip() for v in r] for r in reader if r]

    target = "Diagnosis" if "Diagnosis" in header else "label"
    t = header.index(target)

    # labels -> 0..C-1 in sorted order (Cammeo=0, Osmancik=1 for rice,
    # cmc's 1/2/3 -> 0/1/2)
    raw = [r[t] for r in rows]
    try:
        class_names = sorted(set(raw), key=float)
    except ValueError:
        class_names = sorted(set(raw))
    y = np.array([class_names.index(v) for v in raw])

    num_cols = [i for i, h in enumerate(header) if i != t and not is_categorical(h)]
    cat_cols = [i for i, h in enumerate(header) if i != t and is_categorical(h)]
    X_num = np.array([[float(r[i]) for i in num_cols] for r in rows]).reshape(len(rows), -1)
    X_cat = np.array([[r[i] for i in cat_cols] for r in rows], dtype=object).reshape(len(rows), -1)
    return X_num, X_cat, y, class_names


def stratified_folds(y, n_folds=10, seed=589):
    # shuffle each class separately and deal it out into the folds, so every
    # fold has about the same class proportions as the full dataset.
    # gives the same folds as person_a's stratified_folds(y, 10, 589)
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_folds)]
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        for i, part in enumerate(np.array_split(idx, n_folds)):
            folds[i].extend(part.tolist())
    return [np.array(f) for f in folds]


class Preprocessor:
    # everything here is fit on the training folds only.
    # scaling is "none", "minmax" or "zscore" and only touches the numerical
    # columns; categorical columns get one-hot encoded (0/1). a category that
    # never shows up in the training folds just becomes all zeros

    def __init__(self, scaling="zscore"):
        self.scaling = scaling

    def fit(self, X_num, X_cat):
        if self.scaling == "minmax":
            self.shift = X_num.min(axis=0)
            self.scale = X_num.max(axis=0) - self.shift
        elif self.scaling == "zscore":
            self.shift = X_num.mean(axis=0)
            self.scale = X_num.std(axis=0)
        else:
            self.shift = np.zeros(X_num.shape[1])
            self.scale = np.ones(X_num.shape[1])
        # constant columns (lots of the border pixels in digits)
        self.scale = np.where(self.scale == 0, 1.0, self.scale)

        self.categories = [sorted(set(X_cat[:, j])) for j in range(X_cat.shape[1])]
        return self

    def transform(self, X_num, X_cat):
        parts = [(X_num - self.shift) / self.scale]
        for j, cats in enumerate(self.categories):
            onehot = np.zeros((len(X_cat), len(cats)))
            for c, value in enumerate(cats):
                onehot[X_cat[:, j] == value, c] = 1.0
            parts.append(onehot)
        return np.hstack(parts)


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def macro_f1(y_true, y_pred):
    # F1 of every class (one-vs-rest), then the plain average
    scores = []
    for c in np.unique(y_true):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        scores.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    return np.mean(scores)
