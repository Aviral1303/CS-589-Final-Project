# k-NN experiments: stratified 10-fold CV on the 4 project datasets + cmc (EC2)
#
#   python person_c/experiments/run_knn.py              # everything
#   python person_c/experiments/run_knn.py rice credit  # just some datasets
#
# hyperparameters: k = 1, 3, ..., 51 and how the numerical features are
# scaled (none / min-max / z-score), so 26 * 3 = 78 settings per dataset.
# best setting = highest mean macro-F1 over the 10 folds (ties -> higher
# accuracy, then smaller k).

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

from utils import load_data, stratified_folds, Preprocessor, accuracy, macro_f1
from knn import neighbor_labels, predict_from_neighbors

N_FOLDS = 10
SEED = 589
K_VALUES = list(range(1, 52, 2))
SCALINGS = ["none", "minmax", "zscore"]
DATASETS = ["digits", "parkinsons", "rice", "credit", "cmc"]
TABLE_K = [1, 3, 5, 7, 9, 11, 15, 21, 31, 41, 51]

NICE = {"digits": "Digits", "parkinsons": "Parkinson's", "rice": "Rice",
        "credit": "Credit Approval", "cmc": "CMC (EC2)"}
SCALING_NAME = {"none": "no scaling", "minmax": "min-max", "zscore": "z-score"}

METRICS = os.path.join(ROOT, "results", "metrics")
FIGURES = os.path.join(ROOT, "results", "figures")
FOLDS_DIR = os.path.join(ROOT, "results", "folds")


def run_fold(job):
    name, scaling, i = job
    X_num, X_cat, y, _ = load_data(name)
    folds = stratified_folds(y, N_FOLDS, SEED)
    test_idx = folds[i]
    train_idx = np.concatenate([folds[j] for j in range(N_FOLDS) if j != i])

    prep = Preprocessor(scaling).fit(X_num[train_idx], X_cat[train_idx])
    X_train = prep.transform(X_num[train_idx], X_cat[train_idx])
    X_test = prep.transform(X_num[test_idx], X_cat[test_idx])
    y_train, y_test = y[train_idx], y[test_idx]

    max_k = max(K_VALUES)
    test_nb = neighbor_labels(X_test, X_train, y_train, max_k)
    train_nb = neighbor_labels(X_train, X_train, y_train, max_k)

    rows = []
    for k in K_VALUES:
        pred = predict_from_neighbors(test_nb, k)
        train_pred = predict_from_neighbors(train_nb, k)
        rows.append({
            "dataset": name, "algorithm": "knn",
            "configuration": f"k={k} scaling={scaling}",
            "fold": i + 1,
            "accuracy": accuracy(y_test, pred),
            "f1_score": macro_f1(y_test, pred),
            "seed": SEED, "k": k, "scaling": scaling,
            "train_accuracy": accuracy(y_train, train_pred),
        })
    return rows


def summarize(rows):
    out = []
    for scaling in SCALINGS:
        for k in K_VALUES:
            r = [x for x in rows if x["scaling"] == scaling and x["k"] == k]
            acc = np.array([x["accuracy"] for x in r])
            f1 = np.array([x["f1_score"] for x in r])
            tr = np.array([x["train_accuracy"] for x in r])
            out.append({"scaling": scaling, "k": k,
                        "acc_mean": acc.mean(), "acc_std": acc.std(),
                        "f1_mean": f1.mean(), "f1_std": f1.std(),
                        "train_acc_mean": tr.mean(), "train_acc_std": tr.std()})
    best = max(out, key=lambda s: (round(s["f1_mean"], 10), round(s["acc_mean"], 10), -s["k"]))
    for s in out:
        s["best"] = int(s is best)
    return out, best


def save_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields)
        for r in rows:
            w.writerow([f"{r[c]:.5f}" if isinstance(r[c], float) else r[c] for c in fields])


def save_folds(name):
    _, _, y, class_names = load_data(name)
    folds = stratified_folds(y, N_FOLDS, SEED)
    fold_of = np.empty(len(y), dtype=int)
    for i, f in enumerate(folds):
        fold_of[f] = i + 1
    with open(os.path.join(FOLDS_DIR, f"{name}_folds.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["row", "label", "fold"])
        for row in range(len(y)):
            w.writerow([row, class_names[y[row]], fold_of[row]])


def plot_vs_k(name, summary, best):
    s = [x for x in summary if x["scaling"] == best["scaling"]]
    ks = [x["k"] for x in s]

    plt.figure(figsize=(7, 4.5))
    plt.errorbar(ks, [x["train_acc_mean"] for x in s], yerr=[x["train_acc_std"] for x in s],
                 fmt="s--", capsize=3, markersize=4, color="gray", label="training accuracy")
    plt.errorbar(ks, [x["acc_mean"] for x in s], yerr=[x["acc_std"] for x in s],
                 fmt="o-", capsize=3, markersize=4, color="black", label="test accuracy")
    plt.errorbar(ks, [x["f1_mean"] for x in s], yerr=[x["f1_std"] for x in s],
                 fmt="^-", capsize=3, markersize=4, color="tab:blue", label="test macro-F1")
    plt.axvline(best["k"], color="tab:red", linestyle=":", label=f"best k = {best['k']}")
    plt.title(f"k-NN on {NICE[name]} ({SCALING_NAME[best['scaling']]}), stratified 10-fold CV")
    plt.xlabel("Value of k")
    plt.ylabel("Mean over the 10 folds")
    plt.xticks(range(1, 52, 4))
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES, f"knn_{name}.png"), dpi=150)
    plt.close()


def plot_scaling(all_summaries):
    names = list(all_summaries)
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.8))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        for scaling, style in zip(SCALINGS, ["o-", "s-", "^-"]):
            s = [x for x in all_summaries[name] if x["scaling"] == scaling]
            ax.plot([x["k"] for x in s], [x["f1_mean"] for x in s], style,
                    markersize=3, label=SCALING_NAME[scaling])
        ax.set_title(NICE[name])
        ax.set_xlabel("k")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Test macro-F1 (mean of 10 folds)")
    axes[0].legend()
    fig.suptitle("k-NN: effect of feature scaling")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "knn_scaling_comparison.png"), dpi=150)
    plt.close(fig)


def pm(mean, std):
    return f"{mean:.4f} ± {std:.4f}"


def markdown_tables(all_summaries, bests):
    lines = []
    for name, summary in all_summaries.items():
        b = bests[name]
        lines.append(f"### {NICE[name]}\n")
        lines.append(f"Scaling: {SCALING_NAME[b['scaling']]} (the best one for this dataset). "
                     f"Best setting in bold.\n")
        lines.append("| k | Accuracy | Macro-F1 | Training accuracy |")
        lines.append("|---|---|---|---|")
        ks = sorted(set(TABLE_K + [b["k"]]))
        for x in summary:
            if x["scaling"] != b["scaling"] or x["k"] not in ks:
                continue
            cells = [str(x["k"]), pm(x["acc_mean"], x["acc_std"]), pm(x["f1_mean"], x["f1_std"]),
                     pm(x["train_acc_mean"], x["train_acc_std"])]
            if x["best"]:
                cells = [f"**{c}**" for c in cells]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("Best k for each scaling:\n")
        lines.append("| Scaling | Best k | Accuracy | Macro-F1 |")
        lines.append("|---|---|---|---|")
        for scaling in SCALINGS:
            s = [x for x in summary if x["scaling"] == scaling]
            top = max(s, key=lambda x: (round(x["f1_mean"], 10), round(x["acc_mean"], 10), -x["k"]))
            lines.append(f"| {SCALING_NAME[scaling]} | {top['k']} | {pm(top['acc_mean'], top['acc_std'])} | "
                         f"{pm(top['f1_mean'], top['f1_std'])} |")
        lines.append("")

    lines.append("### Best k-NN setting per dataset\n")
    lines.append("| Dataset | k | Scaling | Accuracy | Macro-F1 |")
    lines.append("|---|---|---|---|---|")
    for name, b in bests.items():
        lines.append(f"| {NICE[name]} | {b['k']} | {SCALING_NAME[b['scaling']]} | "
                     f"{pm(b['acc_mean'], b['acc_std'])} | {pm(b['f1_mean'], b['f1_std'])} |")
    return "\n".join(lines) + "\n"


def main(datasets):
    for d in (METRICS, FIGURES, FOLDS_DIR):
        os.makedirs(d, exist_ok=True)

    jobs = [(name, scaling, i) for name in datasets for scaling in SCALINGS for i in range(N_FOLDS)]
    with Pool() as pool:
        results = pool.map(run_fold, jobs)
    rows = [r for fold_rows in results for r in fold_rows]

    all_summaries, bests = {}, {}
    for name in datasets:
        save_folds(name)
        r = [x for x in rows if x["dataset"] == name]
        r.sort(key=lambda x: (SCALINGS.index(x["scaling"]), x["k"], x["fold"]))
        save_csv(os.path.join(METRICS, f"knn_{name}_folds.csv"), r,
                 ["dataset", "algorithm", "configuration", "fold", "accuracy", "f1_score",
                  "seed", "k", "scaling", "train_accuracy"])

        summary, best = summarize(r)
        save_csv(os.path.join(METRICS, f"knn_{name}_summary.csv"), summary,
                 ["scaling", "k", "acc_mean", "acc_std", "f1_mean", "f1_std",
                  "train_acc_mean", "train_acc_std", "best"])
        all_summaries[name], bests[name] = summary, best
        plot_vs_k(name, summary, best)
        print(f"{name:<11} best k={best['k']:<3} {best['scaling']:<7} "
              f"acc {pm(best['acc_mean'], best['acc_std'])}   F1 {pm(best['f1_mean'], best['f1_std'])}")

    if len(datasets) == len(DATASETS):
        best_rows = [{"dataset": n, **b} for n, b in bests.items()]
        save_csv(os.path.join(METRICS, "knn_best.csv"), best_rows,
                 ["dataset", "k", "scaling", "acc_mean", "acc_std", "f1_mean", "f1_std"])
        plot_scaling(all_summaries)
        with open(os.path.join(ROOT, "results", "knn_tables.md"), "w") as f:
            f.write(markdown_tables(all_summaries, bests))


if __name__ == "__main__":
    main(sys.argv[1:] or DATASETS)
