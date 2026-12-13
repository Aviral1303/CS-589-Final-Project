# makes the latex tables for main.tex straight from the result csvs, so every
# number in the report comes from a saved result file.
#
#   python report/make_tables.py
#
# writes report/tables/*.tex (main.tex \input's them)

import csv
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "tables")
DATASETS = ["digits", "parkinsons", "rice", "credit"]
NAMES = {"digits": "Digits", "parkinsons": "Parkinson's", "rice": "Rice",
         "credit": "Credit Approval", "cmc": "CMC"}


def read(path):
    with open(os.path.join(REPO, path)) as f:
        return list(csv.DictReader(f))


def fold_stats(rows, key):
    # rows from a *_folds.csv -> {config: (acc_mean, acc_std, f1_mean, f1_std)}
    # std is np.std (population), same as everyone's runners
    acc, f1 = defaultdict(list), defaultdict(list)
    for r in rows:
        acc[key(r)].append(float(r["accuracy"]))
        f1[key(r)].append(float(r["f1_score"]))
    return {c: (np.mean(acc[c]), np.std(acc[c]), np.mean(f1[c]), np.std(f1[c])) for c in acc}


def pm(m, s):
    return f"{m:.4f} $\\pm$ {s:.4f}"


def bold(cells, on):
    return [f"\\textbf{{{c}}}" for c in cells] if on else cells


def write(name, lines):
    with open(os.path.join(OUT, name + ".tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------- neural network (Aviral) ----------
def nn_table(d):
    lines = ["\\begin{tabular}{llcc}", "\\toprule",
             "Hidden layers & $\\lambda$ & Accuracy & Macro-F1 \\\\", "\\midrule"]
    best = None
    for r in read(f"person_a/results/metrics/nn_{d}_summary.csv"):
        hidden = r["hidden"].replace(",", ", ")
        cells = ["{" + hidden + "}", f"{float(r['lambda']):g}",
                 pm(float(r["acc_mean"]), float(r["acc_std"])),
                 pm(float(r["f1_mean"]), float(r["f1_std"]))]
        if r["best"] == "1":
            best = (hidden, float(r["lambda"]), float(r["acc_mean"]), float(r["f1_mean"]))
        lines.append(" & ".join(bold(cells, r["best"] == "1")) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(f"nn_{d}", lines)
    return best


# ---------- random forest / extra trees (Aryaman) ----------
def tree_table(prefix, d):
    rows = read(f"person_b/results/metrics/{prefix}_{d}_summary.csv")
    sizes = sorted({int(r["min_size"]) for r in rows})
    grid = {(int(r["ntree"]), int(r["min_size"])): r for r in rows}
    lines = ["\\begin{tabular}{c" + "c" * len(sizes) + "}", "\\toprule",
             "ntree & " + " & ".join(f"min. size {s}" for s in sizes) + " \\\\", "\\midrule"]
    best = None
    for nt in sorted({int(r["ntree"]) for r in rows}):
        cells = []
        for s in sizes:
            r = grid[(nt, s)]
            c = f"{float(r['acc_mean']):.4f} / {float(r['f1_mean']):.4f}"
            if r["best"] == "1":
                c = f"\\textbf{{{c}}}"
                best = (nt, s, float(r["acc_mean"]), float(r["acc_std"]),
                        float(r["f1_mean"]), float(r["f1_std"]))
            cells.append(c)
        lines.append(f"{nt} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(f"{prefix}_{d}", lines)
    return best


# ---------- k-NN (Soham) ----------
KS = [1, 3, 5, 7, 9, 11, 15, 21, 31, 41, 51]


def knn_table(d):
    rows = read(f"person_c/results/metrics/knn_{d}_folds.csv")
    stats = fold_stats(rows, lambda r: r["configuration"])
    best_cfg = max(stats, key=lambda c: stats[c][2])
    best_k = int(best_cfg.split()[0][2:])
    best_scale = best_cfg.split()[1].split("=")[1]
    ks = sorted(set(KS) | {best_k})
    lines = ["\\begin{tabular}{ccc}", "\\toprule",
             f"$k$ (scaling: {best_scale}) & Accuracy & Macro-F1 \\\\", "\\midrule"]
    for k in ks:
        a, sa, f, sf = stats[f"k={k} scaling={best_scale}"]
        lines.append(" & ".join(bold([str(k), pm(a, sa), pm(f, sf)], k == best_k)) + " \\\\")
    lines += ["\\midrule", "Scaling (its best $k$) & Accuracy & Macro-F1 \\\\", "\\midrule"]
    for sc in ["none", "minmax", "zscore"]:
        cfgs = [c for c in stats if c.endswith("scaling=" + sc)]
        c = max(cfgs, key=lambda c: stats[c][2])
        a, sa, f, sf = stats[c]
        lines.append(f"{sc} ($k={c.split()[0][2:]}$) & {pm(a, sa)} & {pm(f, sf)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(f"knn_{d}", lines)
    a, sa, f, sf = stats[best_cfg]
    return (best_k, best_scale, a, sa, f, sf)


# ---------- EC3 ensemble (Aviral, using everyone's code) ----------
def ensemble_table():
    rows = read("person_a/results/metrics/ensemble_folds.csv")
    stats = fold_stats(rows, lambda r: (r["dataset"], r["algorithm"],
                                        "ensemble" if r["algorithm"] == "ensemble" else r["configuration"]))
    cols = ["ensemble", "neural_network", "random_forest", "knn"]
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "Dataset & Ensemble & NN member & RF member & $k$-NN member \\\\", "\\midrule"]
    out = {}
    for d in DATASETS:
        cells = []
        for c in cols:
            alg = "ensemble" if c == "ensemble" else "ensemble_member"
            a, sa, f, sf = stats[(d, alg, c)]
            cells.append(f"{a:.4f} / {f:.4f}")
            if c == "ensemble":
                out[d] = (a, sa, f, sf)
        lines.append(f"{NAMES[d]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("ensemble", lines)
    return out


# ---------- summary tables with the gray cells ----------
def summary(rows, datasets, name):
    # rows: list of (label, {dataset: (acc, f1)})
    best = {}
    for d in datasets:
        for m in (0, 1):
            best[(d, m)] = max(round(r[1][d][m], 4) for r in rows)
    lines = ["\\begin{tabular}{l" + "cc" * len(datasets) + "}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{NAMES[d]}}}" for d in datasets) + " \\\\",
             " & " + " & ".join(["Accuracy & F1-Score"] * len(datasets)) + " \\\\", "\\midrule"]
    for label, vals in rows:
        cells = []
        for d in datasets:
            for m in (0, 1):
                v = round(vals[d][m], 4)
                c = f"{v:.4f}"
                cells.append(f"\\cellcolor{{gray!35}}{c}" if v == best[(d, m)] else c)
        lines.append(label + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(name, lines)


def main():
    os.makedirs(OUT, exist_ok=True)
    nn, rf, et, knn = {}, {}, {}, {}
    for d in DATASETS + ["cmc"]:
        b = nn_table(d)
        nn[d] = (b[2], b[3])
        b = tree_table("rf", d)
        rf[d] = (b[2], b[4])
        b = knn_table(d)
        knn[d] = (b[2], b[4])
        print(f"{d:<11} NN {nn[d][0]:.4f}/{nn[d][1]:.4f}  RF {rf[d][0]:.4f}/{rf[d][1]:.4f}  "
              f"kNN {knn[d][0]:.4f}/{knn[d][1]:.4f}")
    for d in DATASETS:
        b = tree_table("et", d)
        et[d] = (b[2], b[4])
    ens = {d: (v[0], v[2]) for d, v in ensemble_table().items()}

    summary([("Neural Network", nn), ("Random Forest", rf),
             ("\\textcolor{red}{$k$-NN (EC1)}", knn),
             ("\\textcolor{red}{Extra Trees (EC4)}", et),
             ("\\textcolor{red}{Ensemble (EC3)}", ens)], DATASETS, "summary")
    summary([("Neural Network", nn), ("Random Forest", rf), ("$k$-NN", knn)], ["cmc"], "summary_cmc")
    print("tables written to", OUT)


if __name__ == "__main__":
    main()
