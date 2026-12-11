# Stratified k-fold splits shared by every algorithm.
#
# Folds depend only on (y, k, seed), so calling stratified_folds with the same
# arguments from any runner gives identical folds -> fair comparisons.

import numpy as np

K = 10
SEED = 589


def stratified_folds(y, k=K, seed=SEED):
    # split each class's indices into k chunks; fold i gets chunk i of every
    # class, so each fold keeps roughly the original class ratio
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for i, chunk in enumerate(np.array_split(idx, k)):
            folds[i].extend(chunk.tolist())
    return [np.sort(np.array(f)) for f in folds]


def split(folds, i):
    # (train_idx, test_idx) for fold i
    test_idx = folds[i]
    train_idx = np.concatenate([folds[j] for j in range(len(folds)) if j != i])
    return train_idx, test_idx
