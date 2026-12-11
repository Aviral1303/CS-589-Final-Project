# Loads the four required datasets into numpy arrays.
#
# Every loader returns (X, y, is_num, class_names):
#   X           float array, categorical columns already one-hot encoded
#   y           int labels 0..C-1
#   is_num      bool per column of X, True = numerical (needs scaling),
#               False = one-hot column (already 0/1, leave alone)
#   class_names original label value for each int class
#
# Column convention from the course CSVs: names ending in "_cat" are
# categorical, everything else is numerical. The label is the "label"
# column, or "Diagnosis" for Parkinson's.

import csv
import os
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA_DIR = os.path.join(ROOT, "Final_Project_CMPSCI_589_Fall2026_Supporting_Files")

FILES = {
    "digits": "digits.csv",
    "parkinsons": "parkinsons.csv",
    "rice": "rice.csv",
    "credit": "credit_approval.csv",
}
LABEL_COLS = ("label", "Diagnosis")
DATASETS = list(FILES)


def _encode_labels(raw):
    # numeric labels sort numerically (so digit 3 -> class 3), strings sort
    # alphabetically (Cammeo -> 0, Osmancik -> 1)
    try:
        keys = sorted(set(raw), key=float)
    except ValueError:
        keys = sorted(set(raw))
    lookup = {k: i for i, k in enumerate(keys)}
    return np.array([lookup[v] for v in raw]), keys


def load_dataset(name):
    path = os.path.join(DATA_DIR, FILES[name])
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    header = list(rows[0].keys())
    label_col = next(c for c in header if c in LABEL_COLS)

    y, class_names = _encode_labels([r[label_col].strip() for r in rows])

    cols, is_num = [], []
    for col in header:
        if col == label_col:
            continue
        vals = [r[col].strip() for r in rows]
        if col.endswith("_cat"):
            cats = sorted(set(vals))
            onehot = np.zeros((len(vals), len(cats)))
            for i, v in enumerate(vals):
                onehot[i, cats.index(v)] = 1.0
            cols.append(onehot)
            is_num += [False] * len(cats)
        else:
            cols.append(np.array([float(v) for v in vals]).reshape(-1, 1))
            is_num.append(True)

    X = np.hstack(cols)
    return X, y, np.array(is_num), class_names
