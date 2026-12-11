# Neural Network — draft report section (Person A)

Numbers below come from `results/metrics/nn_<dataset>_summary.csv`
(run `python experiments/run_neural_network.py`). Draft text, edit before it
goes into `main.tex`.

## Implementation and setup

- **Implementation owner:** Person A. All code is Person A's HW4 code:
  `src/neural_network.py` = HW4 `nn.py`, `src/data.py` = HW4 `data.py`,
  `experiments/run_neural_network.py` = HW4 `experiments.py` +
  `learning_curve.py`. Changes for the final project:
  - `predict()` takes the argmax when there are several output neurons, and
    `labels_to_Y()` makes one-hot targets, so Digits gets 10 sigmoid outputs.
    Binary datasets keep HW4's single output neuron thresholded at 0.5.
  - The loader reads the new CSVs: the label column can be `Diagnosis`, and
    string labels such as Cammeo/Osmancik are mapped to 0/1.
  - F1 is macro-F1: HW4's tp/fp/fn F1 computed for every class, then averaged.
  - 10 folds instead of 5, seed 589, shared with the other algorithms.
- The network uses sigmoid units and the cross-entropy cost J with an L2
  penalty λ/(2n)·Σθ², where bias weights are not regularized. Weights start
  uniformly in [−1, 1].
- Training is mini-batch gradient descent with fixed settings for every
  config: α = 1.0, batch size 32, 300 epochs.
- Inputs are min-max scaled using the training folds only. Credit's 9
  categorical attributes are one-hot encoded (15 attributes → 68 inputs).
- The best config is the one with the highest mean macro-F1.

**Why a neural network on each dataset:**
- **Digits** has 64 correlated pixel inputs, and a hidden layer can learn
  stroke features from them.
- **Rice** and **Parkinson's** are all-numerical, so a smooth nonlinear
  boundary should help.
- **Credit** tests how the network copes with mostly one-hot (sparse) inputs.

## Hyperparameter results (mean ± std over 10 folds, best in bold)

### Digits

| Hidden layers | λ | Accuracy | Macro-F1 |
|---|---|---|---|
| [16] | 0.0 | 0.9784 ± 0.0138 | 0.9785 ± 0.0135 |
| [32] | 0.0 | 0.9812 ± 0.0140 | 0.9812 ± 0.0139 |
| [64] | 0.0 | 0.9833 ± 0.0118 | 0.9834 ± 0.0117 |
| [32, 16] | 0.0 | 0.9783 ± 0.0149 | 0.9784 ± 0.0148 |
| [32] | 0.1 | 0.9812 ± 0.0158 | 0.9812 ± 0.0155 |
| **[64]** | **0.1** | **0.9833 ± 0.0135** | **0.9834 ± 0.0133** |
| [32, 16] | 0.1 | 0.9800 ± 0.0136 | 0.9801 ± 0.0136 |
| [32] | 1.0 | 0.9723 ± 0.0201 | 0.9725 ± 0.0196 |
| [16] | 1.0 | 0.9734 ± 0.0173 | 0.9734 ± 0.0172 |
| [32] | 3.0 | 0.9584 ± 0.0204 | 0.9582 ± 0.0204 |

### Parkinson's

| Hidden layers | λ | Accuracy | Macro-F1 |
|---|---|---|---|
| [16] | 0.0 | 0.8701 ± 0.0613 | 0.8159 ± 0.0867 |
| **[32]** | **0.0** | **0.8753 ± 0.0563** | **0.8209 ± 0.0814** |
| [64] | 0.0 | 0.8703 ± 0.0561 | 0.8180 ± 0.0791 |
| [32, 16] | 0.0 | 0.8667 ± 0.0600 | 0.8142 ± 0.0738 |
| [32] | 0.1 | 0.8501 ± 0.0625 | 0.7840 ± 0.0821 |
| [64] | 0.1 | 0.8548 ± 0.0681 | 0.7904 ± 0.0905 |
| [32, 16] | 0.1 | 0.8612 ± 0.0466 | 0.7836 ± 0.0791 |
| [32] | 1.0 | 0.8517 ± 0.0573 | 0.7523 ± 0.1109 |
| [16] | 1.0 | 0.8515 ± 0.0667 | 0.7540 ± 0.1202 |
| [32] | 3.0 | 0.7992 ± 0.0547 | 0.5667 ± 0.1582 |

### Rice

| Hidden layers | λ | Accuracy | Macro-F1 |
|---|---|---|---|
| [16] | 0.0 | 0.9236 ± 0.0199 | 0.9215 ± 0.0210 |
| [32] | 0.0 | 0.9220 ± 0.0190 | 0.9199 ± 0.0200 |
| [64] | 0.0 | 0.9223 ± 0.0191 | 0.9202 ± 0.0202 |
| **[32, 16]** | **0.0** | **0.9241 ± 0.0200** | **0.9221 ± 0.0210** |
| [32] | 0.1 | 0.9226 ± 0.0222 | 0.9203 ± 0.0236 |
| [64] | 0.1 | 0.9223 ± 0.0228 | 0.9200 ± 0.0243 |
| [32, 16] | 0.1 | 0.9213 ± 0.0238 | 0.9188 ± 0.0254 |
| [32] | 1.0 | 0.9084 ± 0.0377 | 0.9046 ± 0.0424 |
| [16] | 1.0 | 0.9113 ± 0.0333 | 0.9079 ± 0.0367 |
| [32] | 3.0 | 0.8976 ± 0.0546 | 0.8924 ± 0.0615 |

### Credit Approval

| Hidden layers | λ | Accuracy | Macro-F1 |
|---|---|---|---|
| [16] | 0.0 | 0.8271 ± 0.0500 | 0.8245 ± 0.0496 |
| [32] | 0.0 | 0.8303 ± 0.0558 | 0.8284 ± 0.0553 |
| [64] | 0.0 | 0.8301 ± 0.0439 | 0.8283 ± 0.0435 |
| [32, 16] | 0.0 | 0.8334 ± 0.0457 | 0.8312 ± 0.0456 |
| [32] | 0.1 | 0.8393 ± 0.0381 | 0.8371 ± 0.0376 |
| [64] | 0.1 | 0.8393 ± 0.0404 | 0.8375 ± 0.0397 |
| [32, 16] | 0.1 | 0.8332 ± 0.0421 | 0.8307 ± 0.0428 |
| [32] | 1.0 | 0.8498 ± 0.0340 | 0.8470 ± 0.0362 |
| **[16]** | **1.0** | **0.8514 ± 0.0373** | **0.8486 ± 0.0393** |
| [32] | 3.0 | 0.8436 ± 0.0403 | 0.8399 ± 0.0442 |

## Learning curves

`results/figures/nn_learning_curve_<dataset>.png` uses the HW4 method. For
the best config:
- Fold 1 is held out as the test set.
- The training set is shuffled once.
- For each n, a fresh network is trained on the first n training examples,
  and J is measured on the test set. The step size gives about 30 points.

The plotted J is unregularized (cross-entropy only). The penalty term in
`cost()` divides by the test-set size, so with λ > 0 it would grow with the
weights and hide how good the predictions are. This only matters for Credit,
where λ = 1. Because each point is a single training run on a single fold,
there are isolated spikes. These are unlucky runs, not a trend.

## Interpretation (draft)

- **Digits** (best: [64], λ = 0.1, 98.3%).
  - Width matters most: going from 16 to 32 to 64 hidden units helps each
    time, because 64 inputs and 10 classes need enough hidden features.
  - A second layer ([32, 16]) does not help: the 16-unit layer is a
    bottleneck in front of 10 outputs.
  - λ = 0.1 is neutral, and λ ≥ 1 underfits (95.8% at λ = 3).
  - The curve drops from J ≈ 1.18 at n = 50 to ≈0.4 at n = 250, then keeps
    falling slowly to ≈0.17 at n = 1600. More data would still help a little.
- **Parkinson's** (best: [32], λ = 0, 87.5% accuracy, 0.821 macro-F1).
  - Macro-F1 is well below accuracy because of the class imbalance
    (147 Parkinson's vs 48 healthy): the minority class gets lower F1.
  - Any regularization hurts. At λ = 3, macro-F1 drops to 0.57 because
    shrinking the weights pushes the network toward always predicting the
    majority class.
  - With about 175 training examples the fold-to-fold std is large
    (±0.06–0.09), so the top λ = 0 configs are within noise of each other.
  - The curve is noisy for small n (only 20 test examples), then trends down
    to ≈0.17 at the full training set without clearly flattening.
- **Rice** (best: [32, 16], λ = 0, 92.4%).
  - All λ ≤ 0.1 configs are within about 0.3% of each other. With only 7
    features the boundary is simple, so extra capacity does not matter, and
    λ ≥ 1 only hurts.
  - The curve is already near its floor at n ≈ 500 (J ≈ 0.16) and stays
    flat apart from one spike. The remaining ~8% error comes from the two
    species overlapping in feature space, not from too little data.
- **Credit** (best: [16], λ = 1.0, 85.1%).
  - This is the only dataset where strong regularization helps: +1.8% over
    the best λ = 0 config. λ = 3 is worse again, so λ = 1 is the peak.
  - There are 68 inputs, many of them sparse one-hot columns, and only about
    590 training rows, so an unregularized network can memorize rare
    categories.
  - The curve falls to about 0.29 by n ≈ 240 and is flat after that, apart
    from a few spikes from single runs.

## EC3 ensemble status

- `src/ensemble.py` and `experiments/run_ensemble.py` are done.
  - Each member trains on its own bootstrap sample of the training fold, and
    scaling is fitted on that bootstrap sample.
  - The prediction is a majority vote. Ties (only possible on Digits) go to
    the earliest member in the list, which is the NN.
- Still waiting on two modules, both with
  `train_model(X_train, y_train, params, n_classes, seed)`:
  - `src/random_forest.py` from Person B
  - `src/knn.py` from Person C
- Their best params per dataset also need to go into `member_params()`.
- `--nn-smoke` (three NNs) only tests the pipeline. Its results are not for
  the report.
