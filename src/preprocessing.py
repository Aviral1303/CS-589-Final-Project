# Min-max scaling fitted on the training fold only (from Person A's HW4).
# One-hot columns are already 0/1 and are left untouched.

import numpy as np


def fit_minmax(X_train, is_num):
    lo = X_train.min(axis=0)
    hi = X_train.max(axis=0)
    lo = np.where(is_num, lo, 0.0)
    hi = np.where(is_num, hi, 1.0)
    return lo, hi


def apply_minmax(X, lo, hi):
    rng = hi - lo
    rng = np.where(rng == 0, 1.0, rng)   # constant column, avoid divide by 0
    return (X - lo) / rng
