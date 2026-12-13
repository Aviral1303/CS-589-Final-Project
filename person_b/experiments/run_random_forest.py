# Random Forest experiments: stratified 10-fold CV on every dataset for each
# combination of ntree and minimum_size_for_split.
#
#   python person_b/experiments/run_random_forest.py              # all 5 datasets
#   python person_b/experiments/run_random_forest.py rice credit  # only some
#
# run_extra_trees.py reuses main() from this file with the Extra Trees builder.

import csv
import os
import sys
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from extra_trees import build_extra_trees
from helpers import load_dataset, stratified_folds, accuracy, macro_f1
from random_forest import build_forest, tree_votes, majority_vote

K = 10
SEED = 589
NTREES = [1, 5, 10, 25, 50, 100]
MIN_SIZES = [1, 10, 20]     # minimum_size_for_split, 1 = grow every tree fully
CONFIGS = [(ntree, min_size) for min_size in MIN_SIZES for ntree in NTREES]

DATASETS = ["digits", "parkinsons", "rice", "credit", "cmc"]
BUILDERS = {"random_forest": build_forest, "extra_trees": build_extra_trees}
PREFIX = {"random_forest": "rf", "extra_trees": "et"}

METRICS_DIR = os.path.join(ROOT, "results", "metrics")
FIGURES_DIR = os.path.join(ROOT, "results", "figures")


def run_fold(job):
    # accuracy and macro-F1 of every configuration on one fold
    algorithm, dataset, i = job
    X, y, is_numerical = load_dataset(dataset)
    folds = stratified_folds(y, K, SEED)
    test = folds[i]
    train = np.concatenate([folds[j] for j in range(K) if j != i])

    scores = []
    for ntree, min_size in CONFIGS:
        rng = np.random.default_rng(SEED + i)
        forest = BUILDERS[algorithm](X[train], y[train], is_numerical, ntree, rng, min_size)
        pred = majority_vote(tree_votes(forest, X[test]), len(np.unique(y)))
        scores.append((accuracy(y[test], pred), macro_f1(y[test], pred)))
    return scores


def plot(algorithm, dataset, mean, std, best_min_size):
    # accuracy and macro-F1 against ntree, for the best minimum_size_for_split
    rows = [c for c, (_, min_size) in enumerate(CONFIGS) if min_size == best_min_size]
    plt.figure(figsize=(6, 4))
    for j, metric in enumerate(["accuracy", "macro-F1"]):
        plt.errorbar(NTREES, mean[rows, j], yerr=std[rows, j], marker="o", capsize=3, label=metric)
    plt.xscale("log")
    plt.xticks(NTREES, NTREES)
    plt.xlabel("ntree")
    plt.ylabel("mean over 10 folds (bars: std)")
    plt.title(f"{algorithm.replace('_', ' ')} on {dataset} (minimum_size_for_split = {best_min_size})")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, f"{PREFIX[algorithm]}_{dataset}.png"), dpi=150)
    plt.close()


def main(algorithm, datasets):
    os.makedirs(METRICS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    with Pool() as pool:
        results = pool.map(run_fold, [(algorithm, d, i) for d in datasets for i in range(K)])

    for n, dataset in enumerate(datasets):
        scores = np.array(results[n * K:(n + 1) * K])   # fold x configuration x (accuracy, f1)
        mean, std = scores.mean(axis=0), scores.std(axis=0)
        best = int(np.argmax(mean[:, 1]))               # highest mean macro-F1

        name = f"{PREFIX[algorithm]}_{dataset}"
        with open(os.path.join(METRICS_DIR, f"{name}_folds.csv"), "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["dataset", "algorithm", "configuration", "fold", "accuracy", "f1_score", "seed"])
            for c, (ntree, min_size) in enumerate(CONFIGS):
                for i in range(K):
                    w.writerow([dataset, algorithm, f"ntree={ntree} min_size={min_size}", i + 1,
                                f"{scores[i, c, 0]:.5f}", f"{scores[i, c, 1]:.5f}", SEED])
        with open(os.path.join(METRICS_DIR, f"{name}_summary.csv"), "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["ntree", "min_size", "acc_mean", "acc_std", "f1_mean", "f1_std", "best"])
            for c, (ntree, min_size) in enumerate(CONFIGS):
                w.writerow([ntree, min_size, f"{mean[c, 0]:.4f}", f"{std[c, 0]:.4f}",
                            f"{mean[c, 1]:.4f}", f"{std[c, 1]:.4f}", int(c == best)])

        print(f"\n{algorithm} on {dataset}")
        print("ntree  min_size  accuracy          macro-F1")
        for c, (ntree, min_size) in enumerate(CONFIGS):
            print(f"{ntree:5d}  {min_size:8d}  {mean[c, 0]:.4f} ± {std[c, 0]:.4f}   "
                  f"{mean[c, 1]:.4f} ± {std[c, 1]:.4f}{'   <- best' if c == best else ''}")
        plot(algorithm, dataset, mean, std, CONFIGS[best][1])


if __name__ == "__main__":
    main("random_forest", sys.argv[1:] or DATASETS)
