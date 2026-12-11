# HW4 - neural net + backprop (vectorized version)
# Implementation owner: Person A. Taken from Person A's HW4 unchanged,
# except predict() now handles multiclass outputs and the helpers at the
# bottom (labels_to_Y, train_model) were added for the final project.
#
# Notation follows lecture: thetas[l] holds the weights going INTO layer l+2,
# one row per neuron, and column 0 of every row is that neuron's bias weight.
# Everything is done with whole matrices (n instances at a time) so training
# on the real datasets doesn't take forever.

import numpy as np


def sigmoid(z):
    # clip so np.exp doesn't overflow on big negative z (was getting warnings)
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def add_bias_col(A):
    # stick a column of 1s in front -> the "+1" bias neuron
    return np.hstack([np.ones((A.shape[0], 1)), A])


class NeuralNet:

    def __init__(self, layer_sizes, lam=0.0, thetas=None, seed=None):
        # layer_sizes like [n_inputs, h1, h2, ..., n_outputs], no bias counted
        self.layer_sizes = list(layer_sizes)
        self.lam = lam

        if thetas is not None:
            # used for the reference examples where weights are given to us
            self.thetas = [np.array(t, dtype=float) for t in thetas]
        else:
            # random init in [-1, 1] like the hint says
            rng = np.random.default_rng(seed)
            self.thetas = []
            for i in range(len(layer_sizes) - 1):
                n_in = layer_sizes[i]
                n_out = layer_sizes[i + 1]
                self.thetas.append(rng.uniform(-1, 1, size=(n_out, n_in + 1)))

    # ------------------------------------------------------------------
    # forward pass
    # ------------------------------------------------------------------
    def forward(self, X):
        # returns the list of activations (with bias for every layer except
        # the last one) and the list of z's, so backprop + printing can reuse them
        X = np.atleast_2d(X)
        a = add_bias_col(X)
        acts = [a]
        zs = [None]   # no z for the input layer, keeps indices lined up

        n_layers = len(self.thetas)
        for l, theta in enumerate(self.thetas):
            z = a @ theta.T
            a = sigmoid(z)
            if l < n_layers - 1:
                a = add_bias_col(a)   # hidden layers get a bias neuron
            zs.append(z)
            acts.append(a)
        return acts, zs

    def predict_proba(self, X):
        acts, _ = self.forward(X)
        return acts[-1]

    def predict(self, X):
        f = self.predict_proba(X)
        if f.shape[1] == 1:
            # one output neuron -> threshold at 0.5
            return (f[:, 0] >= 0.5).astype(int)
        # one output neuron per class -> pick the most active one
        return np.argmax(f, axis=1)

    # ------------------------------------------------------------------
    # cost J
    # ------------------------------------------------------------------
    def instance_costs(self, X, Y):
        # unregularized cost of each instance, summed over output neurons
        f = self.predict_proba(X)
        Y = np.atleast_2d(Y)
        eps = 1e-12   # so log(0) doesn't blow up
        per = -Y * np.log(f + eps) - (1 - Y) * np.log(1 - f + eps)
        return per.sum(axis=1)

    def reg_term(self, n):
        # lambda/(2n) * sum of squared weights, skipping the bias column
        s = sum(np.sum(theta[:, 1:] ** 2) for theta in self.thetas)
        return (self.lam / (2.0 * n)) * s

    def cost(self, X, Y):
        n = np.atleast_2d(X).shape[0]
        return self.instance_costs(X, Y).mean() + self.reg_term(n)

    # ------------------------------------------------------------------
    # backprop
    # ------------------------------------------------------------------
    def backprop(self, X, Y, n_total=None):
        # returns (regularized avg gradients, deltas) where deltas[l] matches
        # acts[l]; deltas[0] is None since inputs don't get a delta
        #
        # n_total = size of the whole training set. With mini-batches X is only
        # one batch, but the penalty in J is lambda/(2n) with n = full training
        # set, so the regularization gradient is lambda/n_total * theta.
        X = np.atleast_2d(X)
        Y = np.atleast_2d(Y)
        n = X.shape[0]
        if n_total is None:
            n_total = n   # full-batch case, e.g. the reference examples
        acts, _ = self.forward(X)
        L = len(acts)

        deltas = [None] * L
        deltas[-1] = acts[-1] - Y   # output layer delta = f(x) - y

        # go backwards through the hidden layers (not the input one)
        for l in range(L - 2, 0, -1):
            theta = self.thetas[l]           # weights from layer l to l+1
            d = deltas[l + 1] @ theta        # includes the bias column
            d = d[:, 1:]                     # bias neuron has no delta
            a_hidden = acts[l][:, 1:]
            deltas[l] = d * a_hidden * (1 - a_hidden)

        grads = []
        for l, theta in enumerate(self.thetas):
            # sum over instances of delta^(l+1) * a^(l)^T, then average
            D = deltas[l + 1].T @ acts[l]
            P = self.lam * theta
            P[:, 0] = 0.0                    # don't regularize bias weights
            grads.append(D / n + P / n_total)
        return grads, deltas

    # ------------------------------------------------------------------
    # training (mini-batch gradient descent, fixed number of epochs)
    # ------------------------------------------------------------------
    def train(self, X, Y, alpha=1.0, epochs=300, batch_size=32, seed=None):
        # stopping criterion = fixed number m of epochs (one epoch = every
        # training instance seen once)
        X = np.atleast_2d(X)
        Y = np.atleast_2d(Y)
        n = X.shape[0]
        rng = np.random.default_rng(seed)

        for ep in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                grads, _ = self.backprop(X[idx], Y[idx], n_total=n)
                for l in range(len(self.thetas)):
                    self.thetas[l] -= alpha * grads[l]


# ----------------------------------------------------------------------
# final-project helpers
# ----------------------------------------------------------------------
def labels_to_Y(y, n_classes):
    # binary -> one output neuron with target 0/1 (same as HW4)
    # multiclass -> one output neuron per class, one-hot targets
    y = np.asarray(y)
    if n_classes == 2:
        return y.reshape(-1, 1).astype(float)
    Y = np.zeros((len(y), n_classes))
    Y[np.arange(len(y)), y] = 1.0
    return Y


def n_outputs(n_classes):
    return 1 if n_classes == 2 else n_classes


def train_model(X_train, y_train, params, n_classes, seed=0):
    # shared interface: model = train_model(...); model.predict(X)
    # X_train must already be scaled. params keys: hidden, lam, alpha,
    # epochs, batch.
    sizes = [X_train.shape[1]] + list(params["hidden"]) + [n_outputs(n_classes)]
    net = NeuralNet(sizes, lam=params["lam"], seed=seed)
    net.train(X_train, labels_to_Y(y_train, n_classes), alpha=params["alpha"],
              epochs=params["epochs"], batch_size=params["batch"], seed=seed)
    return net
