# EC3 ensemble experiments (Person A).
#
#   python person_a/experiments/run_ensemble.py             # NN + Random Forest + k-NN
#   python person_a/experiments/run_ensemble.py --nn-smoke  # 3 NNs only, pipeline test
#
# Stratified 10-fold CV (same folds as every other algorithm) on the four
# required datasets. Each member uses its best hyperparameters per dataset.
#
# Needs from Person B: person_b/src/random_forest.py with train_model(...)
# Needs from Person C: person_c/src/knn.py with train_model(...)
# (any person_*/src folder in the repo is searched)
# (signature in src/ensemble.py). Fill in their best params in
# member_params() once their tuning results are in.

import csv
import importlib
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
# teammates' code: any person_*/src folder next to this one
REPO = os.path.join(ROOT, "..")
for d in sorted(os.listdir(REPO)):
    if d.startswith("person_") and os.path.isdir(os.path.join(REPO, d, "src")):
        sys.path.append(os.path.join(REPO, d, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import load_dataset, stratified_folds, FILES
from ensemble import MajorityVoteEnsemble
import neural_network
from run_neural_network import K, SEED, ALPHA, EPOCHS, BATCH, accuracy_and_f1

FIXED = dict(alpha=ALPHA, epochs=EPOCHS, batch=BATCH)

METRICS_DIR = os.path.join(ROOT, "results", "metrics")
SMOKE = "--nn-smoke" in sys.argv


def best_nn_params(dataset):
    # best row of the NN summary written by run_neural_network.py
    with open(os.path.join(METRICS_DIR, f"nn_{dataset}_summary.csv")) as f:
        row = next(r for r in csv.DictReader(f) if r["best"] == "1")
    hidden = [int(h) for h in row["hidden"].strip("[]").split(",")]
    return {"hidden": hidden, "lam": float(row["lambda"]), **FIXED}


def member_params(dataset):
    nn = best_nn_params(dataset)
    if SMOKE:
        return [
            ("nn_best", neural_network.train_model, nn),
            ("nn_16", neural_network.train_model, {**FIXED, "hidden": [16], "lam": nn["lam"]}),
            ("nn_32_16", neural_network.train_model, {**FIXED, "hidden": [32, 16], "lam": nn["lam"]}),
        ]
    try:
        rf = importlib.import_module("random_forest")
        knn = importlib.import_module("knn")
    except ModuleNotFoundError as e:
        raise SystemExit(f"{e}: add it to person_b/src or person_c/src (see person_a/src/ensemble.py for the "
                         "train_model interface), or run with --nn-smoke")
    # TODO(Person B / Person C): replace with your best config per dataset
    rf_params = {"digits": None, "parkinsons": None, "rice": None, "credit": None}[dataset]
    knn_params = {"digits": None, "parkinsons": None, "rice": None, "credit": None}[dataset]
    if rf_params is None or knn_params is None:
        raise SystemExit(f"fill in Random Forest / k-NN params for {dataset} in member_params()")
    # strongest member first: it breaks multiclass ties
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
    for d in datasets:      # fail fast before spawning workers
        member_params(d)
    with Pool() as pool:
        rows = pool.map(run_fold, [(d, i) for d in datasets for i in range(K)])

    name = "ensemble_nn_smoke" if SMOKE else "ensemble"
    os.makedirs(METRICS_DIR, exist_ok=True)
    with open(os.path.join(METRICS_DIR, f"{name}_folds.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "algorithm", "configuration", "fold",
                    "accuracy", "f1_score", "seed"])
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
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args or list(FILES))
