# 10-fold stratified CV over a bunch of architectures + lambdas, then the
# learning curve for the best one. Mostly my HW4 experiments.py and
# learning_curve.py put together.
#
#   python person_a/experiments/run_neural_network.py            # all 4 datasets + cmc
#   python person_a/experiments/run_neural_network.py credit     # just one

import os
import sys
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")   # just save the png, don't pop up a window
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from neural_network import NeuralNet
from data import load_dataset, fit_minmax, apply_minmax, stratified_folds, labels_to_Y, FILES

OUT_METRICS = os.path.join(ROOT, "results", "metrics")
OUT_FIGS = os.path.join(ROOT, "results", "figures")

# ---- things I've been tweaking ----
K = 10
SEED = 589            # same folds for every algorithm in the group
EPOCHS = 300          # m, the fixed number of passes over the training set
ALPHA = 1.0
BATCH = 32
CONFIGS = [           # (hidden layers, lambda); input/output sizes get added per dataset
    ([16], 0.0),
    ([32], 0.0),
    ([64], 0.0),
    ([32, 16], 0.0),
    ([32], 0.1),
    ([64], 0.1),
    ([32, 16], 0.1),
    ([32], 1.0),
    ([16], 1.0),
    ([32], 3.0),
    ([32], 5.0),
    ([32], 10.0),
]


def accuracy_and_f1(y_true, y_pred):
    # in HW4 this was F1 for class 1 only. we're using macro-F1 for the
    # project so just do it for every class and take the mean
    acc = np.mean(y_pred == y_true)
    f1s = []
    for c in np.unique(y_true):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)
    return acc, np.mean(f1s)


def make_net(n_inputs, hidden, lam, n_classes, seed):
    n_out = 1 if n_classes == 2 else n_classes
    return NeuralNet([n_inputs] + hidden + [n_out], lam=lam, seed=seed)


def one_fold(args):
    name, hidden, lam, i = args
    X, y, is_num = load_dataset(name)
    C = len(np.unique(y))
    folds = stratified_folds(y, k=K, seed=SEED)
    test_idx = folds[i]
    train_idx = np.concatenate([folds[j] for j in range(K) if j != i])

    # normalize using only the training part of this split
    lo, hi = fit_minmax(X[train_idx], is_num)
    X_tr = apply_minmax(X[train_idx], lo, hi)
    X_te = apply_minmax(X[test_idx], lo, hi)

    net = make_net(X.shape[1], hidden, lam, C, seed=SEED + i)
    net.train(X_tr, labels_to_Y(y[train_idx], C), alpha=ALPHA, epochs=EPOCHS,
              batch_size=BATCH, seed=SEED + i)
    return accuracy_and_f1(y[test_idx], net.predict(X_te))


def curve_data(name):
    # fold 1 is the test set, the other 9 folds are the training set
    X, y, is_num = load_dataset(name)
    C = len(np.unique(y))
    folds = stratified_folds(y, k=K, seed=SEED)
    test_idx = folds[0]
    train_idx = np.concatenate(folds[1:])

    # shuffle the training set once so the first n examples are a random
    # sample and not e.g. all one class
    rng = np.random.default_rng(SEED)
    train_idx = rng.permutation(train_idx)

    lo, hi = fit_minmax(X[train_idx], is_num)
    X_tr = apply_minmax(X[train_idx], lo, hi)
    X_te = apply_minmax(X[test_idx], lo, hi)
    return X_tr, labels_to_Y(y[train_idx], C), X_te, labels_to_Y(y[test_idx], C), C


def curve_point(args):
    # J on the test set for a network trained on the first n examples.
    # 5 runs with different seeds averaged, a single run with alpha=1 can
    # land somewhere bad and shows up as a spike
    name, hidden, lam, n = args
    X_tr, Y_tr, X_te, Y_te, C = curve_data(name)
    runs = []
    for s in range(5):
        net = make_net(X_tr.shape[1], hidden, lam, C, seed=SEED + s)
        net.train(X_tr[:n], Y_tr[:n], alpha=ALPHA, epochs=EPOCHS,
                  batch_size=BATCH, seed=SEED + s)
        runs.append(net.instance_costs(X_te, Y_te).mean())
    return np.mean(runs)


def learning_curve(name, hidden, lam, pool):
    # same as HW4: train a new network on the first n training examples and
    # check J on a held-out fold.
    # plotting J without the regularization part, otherwise with lambda > 0
    # the penalty (divided by the small test set size) takes over the plot
    X_tr, _, _, _, C = curve_data(name)
    step = max(5, len(X_tr) // 30 // 5 * 5)   # ~30 points, multiple of 5
    ns = list(range(step, len(X_tr) + 1, step))
    Js = pool.map(curve_point, [(name, hidden, lam, n) for n in ns])

    sizes = [X_tr.shape[1]] + hidden + [1 if C == 2 else C]
    plt.figure(figsize=(7, 4.5))
    plt.plot(ns, Js, marker=".", markersize=3)
    plt.xlabel("number of training examples")
    plt.ylabel("J on test set (without regularization)")
    plt.title(f"{name}: {sizes}, lambda={lam}, alpha={ALPHA}, avg of 5 runs")
    plt.grid(alpha=0.3)
    out = os.path.join(OUT_FIGS, f"nn_learning_curve_{name}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    with open(os.path.join(OUT_METRICS, f"nn_learning_curve_{name}.csv"), "w") as f:
        f.write("n_train,J_test\n")
        for n, J in zip(ns, Js):
            f.write(f"{n},{J:.5f}\n")
    return out


def main(name, pool):
    X, y, _ = load_dataset(name)
    C = len(np.unique(y))
    print(f"{name}: {X.shape[0]} instances, {X.shape[1]} features after one-hot")
    print(f"alpha={ALPHA}, epochs={EPOCHS}, batch={BATCH}, k={K}\n")

    jobs = [(name, h, lam, i) for h, lam in CONFIGS for i in range(K)]
    scores = pool.map(one_fold, jobs)

    results = []
    print(f"{'architecture':<22}{'lambda':>8}{'acc':>18}{'F1':>18}")
    for c, (hidden, lam) in enumerate(CONFIGS):
        accs = np.array([s[0] for s in scores[c * K:(c + 1) * K]])
        f1s = np.array([s[1] for s in scores[c * K:(c + 1) * K]])
        arch = str([X.shape[1]] + hidden + [1 if C == 2 else C])
        print(f"{arch:<22}{lam:>8}{accs.mean():>10.4f} ± {accs.std():.4f}"
              f"{f1s.mean():>10.4f} ± {f1s.std():.4f}")
        results.append((hidden, lam, accs, f1s))

    # best = highest mean F1
    best = max(results, key=lambda r: r[3].mean())
    print(f"\nbest: hidden={best[0]} lambda={best[1]}")

    with open(os.path.join(OUT_METRICS, f"nn_{name}_folds.csv"), "w") as f:
        f.write("dataset,algorithm,configuration,fold,accuracy,f1_score,seed\n")
        for hidden, lam, accs, f1s in results:
            for i in range(K):
                f.write(f"{name},neural_network,\"hidden={hidden} lambda={lam}\","
                        f"{i + 1},{accs[i]:.5f},{f1s[i]:.5f},{SEED}\n")
    with open(os.path.join(OUT_METRICS, f"nn_{name}_summary.csv"), "w") as f:
        f.write("hidden,lambda,acc_mean,acc_std,f1_mean,f1_std,best\n")
        for hidden, lam, accs, f1s in results:
            f.write(f"\"{hidden}\",{lam},{accs.mean():.4f},{accs.std():.4f},"
                    f"{f1s.mean():.4f},{f1s.std():.4f},{int(hidden == best[0] and lam == best[1])}\n")

    print("saved", learning_curve(name, best[0], best[1], pool), "\n")


if __name__ == "__main__":
    os.makedirs(OUT_METRICS, exist_ok=True)
    os.makedirs(OUT_FIGS, exist_ok=True)
    with Pool() as pool:
        for name in (sys.argv[1:] or list(FILES)):
            main(name, pool)
