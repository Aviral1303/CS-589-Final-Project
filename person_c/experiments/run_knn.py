# k-NN with stratified 10-fold CV on the 4 datasets + cmc (EC2)
#   python person_c/experiments/run_knn.py
#   python person_c/experiments/run_knn.py rice credit
#
# hyperparameters: k = 1, 3, ..., 51 and the scaling of the numerical
# attributes (none / min-max / z-score) -> 78 settings per dataset.
# best setting = highest mean macro-F1 over the 10 folds

import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from utils import load_data, stratified_folds, scale, one_hot, accuracy, macro_f1
from knn import neighbor_labels, vote

SEED = 589
K_VALUES = list(range(1, 52, 2))
SCALINGS = ["none", "minmax", "zscore"]


def run(name):
    X_num, X_cat, y = load_data(name)
    folds = stratified_folds(y, 10, SEED)

    rows = []
    scores = {}   # (scaling, k) -> [test acc, test f1, train acc] for each fold
    for scaling in SCALINGS:
        for i in range(10):
            test_idx = folds[i]
            train_idx = np.concatenate(folds[:i] + folds[i + 1:])

            train_num, test_num = scale(X_num[train_idx], X_num[test_idx], scaling)
            train_cat, test_cat = one_hot(X_cat[train_idx], X_cat[test_idx])
            X_train = np.hstack([train_num, train_cat])
            X_test = np.hstack([test_num, test_cat])
            y_train, y_test = y[train_idx], y[test_idx]

            test_nb = neighbor_labels(X_test, X_train, y_train, max(K_VALUES))
            train_nb = neighbor_labels(X_train, X_train, y_train, max(K_VALUES))

            for k in K_VALUES:
                pred = np.array([vote(row[:k]) for row in test_nb])
                train_pred = np.array([vote(row[:k]) for row in train_nb])
                acc, f1 = accuracy(y_test, pred), macro_f1(y_test, pred)
                train_acc = accuracy(y_train, train_pred)
                scores.setdefault((scaling, k), []).append([acc, f1, train_acc])
                rows.append([name, "knn", f"k={k} scaling={scaling}", i + 1,
                             round(acc, 5), round(f1, 5), SEED, round(train_acc, 5)])

    os.makedirs(os.path.join(ROOT, "results", "metrics"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "metrics", f"knn_{name}_folds.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "algorithm", "configuration", "fold", "accuracy", "f1_score", "seed", "train_accuracy"])
        w.writerows(rows)

    mean = {key: np.mean(v, axis=0) for key, v in scores.items()}
    std = {key: np.std(v, axis=0) for key, v in scores.items()}
    best = max(mean, key=lambda key: mean[key][1])

    print(f"\n{name}")
    print("scaling  k    accuracy          macro-F1          train accuracy")
    for key in scores:
        m, s = mean[key], std[key]
        print(f"{key[0]:<8} {key[1]:<4} {m[0]:.4f} ± {s[0]:.4f}   {m[1]:.4f} ± {s[1]:.4f}   "
              f"{m[2]:.4f} ± {s[2]:.4f}" + ("   <- best" if key == best else ""))

    plot(name, best[0], best[1], mean, std)


def plot(name, scaling, best_k, mean, std):
    # same kind of graph as HW1: accuracy vs k with error bars, plus F1
    m = np.array([mean[(scaling, k)] for k in K_VALUES])
    s = np.array([std[(scaling, k)] for k in K_VALUES])

    plt.figure(figsize=(7, 4.5))
    plt.errorbar(K_VALUES, m[:, 2], yerr=s[:, 2], fmt="s--", capsize=3, markersize=4,
                 color="gray", label="training accuracy")
    plt.errorbar(K_VALUES, m[:, 0], yerr=s[:, 0], fmt="o-", capsize=3, markersize=4,
                 color="black", label="test accuracy")
    plt.errorbar(K_VALUES, m[:, 1], yerr=s[:, 1], fmt="^-", capsize=3, markersize=4,
                 color="tab:blue", label="test macro-F1")
    plt.axvline(best_k, color="tab:red", linestyle=":", label=f"best k = {best_k}")
    plt.title(f"k-NN on {name} ({scaling} scaling), stratified 10-fold CV")
    plt.xlabel("Value of k")
    plt.ylabel("Mean over the 10 folds")
    plt.xticks(range(1, 52, 4))
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.join(ROOT, "results", "figures"), exist_ok=True)
    plt.savefig(os.path.join(ROOT, "results", "figures", f"knn_{name}.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    for name in sys.argv[1:] or ["digits", "parkinsons", "rice", "credit", "cmc"]:
        run(name)
