# EC3 - ensemble of NN + random forest + knn, majority vote
#
# members = list of (name, train_fn, params). every train_fn has to work like
#   model = train_fn(X_train, y_train, params, n_classes, seed)
#   model.predict(X)
# so we can treat all three the same way.
#
# like in class, each model gets its own bootstrap of the training fold
# (n draws with replacement). the test fold is never touched here.
#
# ties can only happen on digits (3 models, 10 classes). in that case we go
# with whichever tied class the first model in the list voted for, so put
# the best model first.

import numpy as np

from data import fit_minmax, apply_minmax


class MajorityVoteEnsemble:

    def __init__(self, members, n_classes, is_num, seed=0):
        self.members = members
        self.n_classes = n_classes
        self.is_num = is_num
        self.seed = seed
        self.fitted = []   # (name, lo, hi, model) for each member

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n = X.shape[0]
        self.fitted = []
        for m, (name, train_fn, params) in enumerate(self.members):
            idx = rng.integers(0, n, size=n)          # bootstrap sample
            # scale using this member's bootstrap only
            lo, hi = fit_minmax(X[idx], self.is_num)
            model = train_fn(apply_minmax(X[idx], lo, hi), y[idx], params,
                             self.n_classes, self.seed + m)
            self.fitted.append((name, lo, hi, model))
        return self

    def member_predictions(self, X):
        # one row per model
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
                # tie -> first model's pick among the tied classes
                out[j] = next(v for v in votes[:, j] if v in tied)
        return out
