# Neural Network experiments for the final project (Person A).
#
#   python experiments/run_neural_network.py              # all four datasets
#   python experiments/run_neural_network.py digits rice  # just some
#
# For every dataset:
#   1. stratified 10-fold CV over every config in CONFIGS
#      -> results/metrics/neural_network_folds.csv   (one row per fold/config)
#      -> results/metrics/neural_network_summary.csv (mean/std per config)
#   2. picks the best config (highest mean macro-F1, ties -> accuracy)
#   3. learning curve for the best config: J on the held-out fold vs number
#      of training examples, averaged over the 10 folds. The plot shows the
#      unregularized J (cross-entropy only): the regularized J divides the
#      weight penalty by the small held-out fold size, so with lambda > 0 the
#      penalty dominates and hides how well the network predicts.
#      -> results/figures/nn_learning_curve_<dataset>.png

import csv
import os
import sys
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from datasets import load_dataset, DATASETS
from cross_validation import stratified_folds, split, K, SEED
from preprocessing import fit_minmax, apply_minmax
from metrics import accuracy, macro_f1
from neural_network import train_model, labels_to_Y

METRICS_DIR = os.path.join(ROOT, "results", "metrics")
FIG_DIR = os.path.join(ROOT, "results", "figures")

# held fixed for every config (values that worked well in HW4)
FIXED = dict(alpha=1.0, epochs=300, batch=32)

# hidden-layer sizes x regularization lambda. Same grid on every dataset.
CONFIGS = [
    dict(hidden=[16], lam=0.0),
    dict(hidden=[32], lam=0.0),
    dict(hidden=[64], lam=0.0),
    dict(hidden=[32, 16], lam=0.0),
    dict(hidden=[32], lam=0.1),
    dict(hidden=[64], lam=0.1),
    dict(hidden=[32, 16], lam=0.1),
    dict(hidden=[32], lam=1.0),
    dict(hidden=[16], lam=1.0),
    dict(hidden=[32], lam=3.0),
]

N_CURVE_POINTS = 25


def config_name(cfg):
    return f"hidden={cfg['hidden']} lambda={cfg['lam']}"


def scaled_split(X, is_num, folds, i):
    tr, te = split(folds, i)
    lo, hi = fit_minmax(X[tr], is_num)   # fit on the training folds only
    return tr, te, apply_minmax(X[tr], lo, hi), apply_minmax(X[te], lo, hi)


# ---------------------------------------------------------------- CV
def run_fold(job):
    dataset, ci, i = job
    X, y, is_num, classes = load_dataset(dataset)
    folds = stratified_folds(y, K, SEED)
    tr, te, X_tr, X_te = scaled_split(X, is_num, folds, i)
    params = {**CONFIGS[ci], **FIXED}
    net = train_model(X_tr, y[tr], params, len(classes), seed=SEED + i)
    pred = net.predict(X_te)
    return dataset, ci, i, accuracy(y[te], pred), macro_f1(y[te], pred)


# ------------------------------------------------------- learning curve
def run_curve_fold(job):
    # train fresh nets on the first n (shuffled) training examples of fold i,
    # measure J on that fold's held-out examples
    dataset, ci, i, ns = job
    X, y, is_num, classes = load_dataset(dataset)
    C = len(classes)
    folds = stratified_folds(y, K, SEED)
    tr, te, X_tr, X_te = scaled_split(X, is_num, folds, i)
    order = np.random.default_rng(SEED + i).permutation(len(tr))
    X_tr, y_tr = X_tr[order], y[tr][order]
    params = {**CONFIGS[ci], **FIXED}
    Y_te = labels_to_Y(y[te], C)
    Js, Js_reg = [], []
    for n in ns:
        net = train_model(X_tr[:n], y_tr[:n], params, C, seed=SEED + i)
        Js.append(net.instance_costs(X_te, Y_te).mean())
        Js_reg.append(net.cost(X_te, Y_te))
    return Js, Js_reg


def learning_curve(pool, dataset, ci):
    X, y, _, _ = load_dataset(dataset)
    n_train = min(len(split(stratified_folds(y, K, SEED), i)[0]) for i in range(K))
    ns = sorted(set(np.linspace(10, n_train, N_CURVE_POINTS).astype(int)))
    out = pool.map(run_curve_fold, [(dataset, ci, i, ns) for i in range(K)])
    Js = np.array([o[0] for o in out])
    Js_reg = np.array([o[1] for o in out])
    mean, std = Js.mean(axis=0), Js.std(axis=0)

    cfg = CONFIGS[ci]
    plt.figure(figsize=(7, 4.5))
    plt.plot(ns, mean, marker=".", label="mean over 10 folds")
    plt.fill_between(ns, mean - std, mean + std, alpha=0.2, label="±1 std")
    plt.xlabel("number of training examples")
    plt.ylabel("J on held-out fold (unregularized)")
    plt.title(f"Neural Network, {dataset}: {config_name(cfg)}, "
              f"alpha={FIXED['alpha']}")
    plt.grid(alpha=0.3)
    plt.legend()
    out = os.path.join(FIG_DIR, f"nn_learning_curve_{dataset}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()

    with open(os.path.join(METRICS_DIR, f"nn_learning_curve_{dataset}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n_train", "J_mean", "J_std", "J_regularized_mean"])
        for n, m, sd, r in zip(ns, mean, std, Js_reg.mean(axis=0)):
            w.writerow([n, f"{m:.5f}", f"{sd:.5f}", f"{r:.5f}"])
    return out


# ------------------------------------------------------------------ main
def main(datasets):
    os.makedirs(METRICS_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    jobs = [(d, ci, i) for d in datasets for ci in range(len(CONFIGS)) for i in range(K)]
    with Pool() as pool:
        rows = pool.map(run_fold, jobs)

        fold_path = os.path.join(METRICS_DIR, "neural_network_folds.csv")
        with open(fold_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "algorithm", "configuration", "fold",
                        "accuracy", "f1_score", "seed"])
            for d, ci, i, acc, f1 in rows:
                w.writerow([d, "neural_network", config_name(CONFIGS[ci]), i + 1,
                            f"{acc:.5f}", f"{f1:.5f}", SEED])

        summary, best = [], {}
        for d in datasets:
            print(f"\n=== {d} ===  (alpha={FIXED['alpha']}, epochs={FIXED['epochs']}, "
                  f"batch={FIXED['batch']}, {K}-fold stratified CV)")
            print(f"{'configuration':<28}{'accuracy':>18}{'macro-F1':>18}")
            scored = []
            for ci, cfg in enumerate(CONFIGS):
                accs = np.array([r[3] for r in rows if r[0] == d and r[1] == ci])
                f1s = np.array([r[4] for r in rows if r[0] == d and r[1] == ci])
                scored.append((f1s.mean(), accs.mean(), ci))
                summary.append([d, "neural_network", config_name(cfg),
                                f"{accs.mean():.4f}", f"{accs.std():.4f}",
                                f"{f1s.mean():.4f}", f"{f1s.std():.4f}"])
                print(f"{config_name(cfg):<28}{accs.mean():>10.4f} ± {accs.std():.4f}"
                      f"{f1s.mean():>10.4f} ± {f1s.std():.4f}")
            best[d] = max(scored)[2]
            print(f"best: {config_name(CONFIGS[best[d]])}")

        with open(os.path.join(METRICS_DIR, "neural_network_summary.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "algorithm", "configuration", "accuracy_mean",
                        "accuracy_std", "f1_mean", "f1_std"])
            w.writerows(summary)
        with open(os.path.join(METRICS_DIR, "neural_network_best.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "algorithm", "best_configuration"])
            for d in datasets:
                w.writerow([d, "neural_network", config_name(CONFIGS[best[d]])])

        print()
        for d in datasets:
            print("saved", learning_curve(pool, d, best[d]))


if __name__ == "__main__":
    main(sys.argv[1:] or DATASETS)
