# runs the EC3 ensemble with 10-fold CV on the 4 datasets (same folds as
# everything else). each model uses its best params for that dataset.
#
#   python person_a/experiments/run_ensemble.py
#
# random_forest comes from person_b/src, knn from person_c/src.

import csv
import importlib
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
# so we can import B's and C's code from their folders
REPO = os.path.join(ROOT, "..")
for d in sorted(os.listdir(REPO)):
    if d.startswith("person_") and os.path.isdir(os.path.join(REPO, d, "src")):
        sys.path.append(os.path.join(REPO, d, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import load_dataset, stratified_folds
from ensemble import MajorityVoteEnsemble
import neural_network
from run_neural_network import K, SEED, ALPHA, EPOCHS, BATCH, accuracy_and_f1

FIXED = dict(alpha=ALPHA, epochs=EPOCHS, batch=BATCH)

METRICS_DIR = os.path.join(ROOT, "results", "metrics")
DATASETS = ["digits", "parkinsons", "rice", "credit"]   # EC3 is only on the 4 required ones


def best_nn_params(dataset):
    # read the best NN config from run_neural_network.py's output
    with open(os.path.join(METRICS_DIR, f"nn_{dataset}_summary.csv")) as f:
        row = next(r for r in csv.DictReader(f) if r["best"] == "1")
    hidden = [int(h) for h in row["hidden"].strip("[]").split(",")]
    return {"hidden": hidden, "lam": float(row["lambda"]), **FIXED}


def member_params(dataset):
    nn = best_nn_params(dataset)
    try:
        rf = importlib.import_module("random_forest")
        knn = importlib.import_module("knn")
    except ModuleNotFoundError as e:
        raise SystemExit(f"{e}: needs to be in person_b/src or person_c/src (see "
                         "person_a/src/ensemble.py for the train_model interface)")
    # best Random Forest setting per dataset, from person_b/results/metrics/rf_<dataset>_summary.csv
    rf_params = {"digits": {"ntree": 50, "min_size": 1}, "parkinsons": {"ntree": 100, "min_size": 10},
                 "rice": {"ntree": 50, "min_size": 20}, "credit": {"ntree": 50, "min_size": 1}}[dataset]
    # best k with min-max scaling (the ensemble min-max scales everything),
    # from person_c/results/metrics/knn_<dataset>_folds.csv
    knn_params = {"digits": {"k": 3}, "parkinsons": {"k": 1}, "rice": {"k": 49}, "credit": {"k": 7}}[dataset]
    if rf_params is None:
        raise SystemExit(f"fill in the Random Forest params for {dataset} in member_params()")
    # NN first since it breaks ties on digits
    return [
        ("neural_network", neural_network.train_model, nn),
        ("random_forest", rf.train_model, rf_params),
        ("knn", knn.train_model, knn_params),
    ]


def run_fold(job):
    dataset, i = job
    X, y, is_num = load_dataset(dataset)
    folds = stratified_folds(y, k=K, seed=SEED)
    te = folds[i]
    tr = np.concatenate([folds[j] for j in range(K) if j != i])
    ens = MajorityVoteEnsemble(member_params(dataset), len(np.unique(y)), is_num, seed=SEED + i)
    ens.fit(X[tr], y[tr])
    votes = ens.member_predictions(X[te])
    pred = ens.predict(X[te])
    members = {name: accuracy_and_f1(y[te], v)
               for (name, _, _, _), v in zip(ens.fitted, votes)}
    return (dataset, i) + accuracy_and_f1(y[te], pred) + (members,)


def main(datasets):
    for d in datasets:      # crash here instead of inside the pool
        member_params(d)
    with Pool() as pool:
        rows = pool.map(run_fold, [(d, i) for d in datasets for i in range(K)])

    name = "ensemble"
    os.makedirs(METRICS_DIR, exist_ok=True)
    path = os.path.join(METRICS_DIR, f"{name}_folds.csv")
    # all datasets share one csv, so keep the rows of datasets we didn't rerun
    # (otherwise running just one dataset wipes the others)
    old = []
    if os.path.exists(path):
        with open(path) as f:
            old = [r for r in csv.reader(f)][1:]
        old = [r for r in old if r[0] not in datasets]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "algorithm", "configuration", "fold",
                    "accuracy", "f1_score", "seed"])
        w.writerows(old)
        for d, i, acc, f1, members in rows:
            w.writerow([d, name, "+".join(members), i + 1, f"{acc:.5f}", f"{f1:.5f}", SEED])
            for m, (macc, mf1) in members.items():
                w.writerow([d, f"{name}_member", m, i + 1, f"{macc:.5f}", f"{mf1:.5f}", SEED])

    for d in datasets:
        r = [x for x in rows if x[0] == d]
        accs = np.array([x[2] for x in r])
        f1s = np.array([x[3] for x in r])
        print(f"\n{d}: ensemble acc {accs.mean():.4f} ± {accs.std():.4f}   "
              f"macro-F1 {f1s.mean():.4f} ± {f1s.std():.4f}")
        for m in r[0][4]:
            ma = np.mean([x[4][m][0] for x in r])
            mf = np.mean([x[4][m][1] for x in r])
            print(f"   member {m:<16} acc {ma:.4f}   macro-F1 {mf:.4f}  (bootstrap-trained)")


if __name__ == "__main__":
    main(sys.argv[1:] or DATASETS)
