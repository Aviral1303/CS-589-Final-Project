# EC3 - majority-vote ensemble over different algorithms (Person A).
#
# Each member is (name, train_fn, params). train_fn must follow the shared
# interface every algorithm module exposes:
#
#     model = train_fn(X_train, y_train, params, n_classes, seed)
#     model.predict(X) -> int labels 0..n_classes-1
#
# X passed to train_fn / predict is min-max scaled (one-hot columns left as
# 0/1). Scaling is fitted on each member's own bootstrap sample.
#
# Training (as described in class): every member gets its own bootstrap
# sample (n draws with replacement) from the TRAINING fold only. The
# validation fold never enters a bootstrap or the scaling statistics.
#
# Prediction: majority vote. Tie-break (deterministic): among the tied
# classes, take the vote of the earliest member in the list that voted for
# one of them. Member order therefore doubles as tie-break priority, so list
# the strongest member first. With 3 members and 2 classes there are no ties.

import numpy as np

from preprocessing import fit_minmax, apply_minmax


class MajorityVoteEnsemble:

    def __init__(self, members, n_classes, is_num, seed=0):
        self.members = members
        self.n_classes = n_classes
        self.is_num = is_num
        self.seed = seed
        self.fitted = []   # (name, lo, hi, model)

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n = X.shape[0]
        self.fitted = []
        for m, (name, train_fn, params) in enumerate(self.members):
            idx = rng.integers(0, n, size=n)          # bootstrap sample
            lo, hi = fit_minmax(X[idx], self.is_num)
            model = train_fn(apply_minmax(X[idx], lo, hi), y[idx], params,
                             self.n_classes, self.seed + m)
            self.fitted.append((name, lo, hi, model))
        return self

    def member_predictions(self, X):
        # shape (n_members, n_instances)
        return np.array([model.predict(apply_minmax(X, lo, hi))
                         for _, lo, hi, model in self.fitted])

    def predict(self, X):
        votes = self.member_predictions(X)
        out = np.empty(votes.shape[1], dtype=int)
        for j in range(votes.shape[1]):
            counts = np.bincount(votes[:, j], minlength=self.n_classes)
            tied = np.flatnonzero(counts == counts.max())
            if len(tied) == 1:
                out[j] = tied[0]
            else:
                out[j] = next(v for v in votes[:, j] if v in tied)
        return out
