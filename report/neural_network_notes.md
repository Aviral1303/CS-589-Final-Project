# Neural Network — draft report section (Person A)

Numbers below are generated from `results/metrics/neural_network_summary.csv`
(run `python experiments/run_neural_network.py`). Draft text, edit freely
before it goes into `main.tex`.

## Implementation and setup

- **Implementation owner:** Person A (HW4 backprop network, `src/neural_network.py`).
  Only change: `predict()` takes the argmax over output neurons when there is
  more than one, so Digits uses 10 sigmoid outputs with one-hot targets.
  Binary datasets keep HW4's single output neuron thresholded at 0.5.
- Sigmoid units, cross-entropy cost J with L2 penalty λ/(2n)·Σθ² (bias weights
  not regularized), weights initialised uniformly in [−1, 1].
- Mini-batch gradient descent, held fixed for every config:
  learning rate α = 1.0, batch size 32, 300 epochs.
- Preprocessing: min-max scaling fitted on the training folds only; Credit's
  9 categorical attributes one-hot encoded (15 → 68 inputs).
- Evaluation: stratified 10-fold CV (seed 589, same folds as RF and k-NN),
  accuracy and macro-F1. Best config = highest mean macro-F1.

**Why a neural network on each dataset:** Digits has 64 correlated pixel
inputs where a hidden layer can learn stroke features; Rice and Parkinson's
are all-numerical, where a smooth nonlinear boundary should help;
Credit tests how the network copes with a mostly one-hot (sparse) input.

## Hyperparameter results (mean ± std over 10 folds, best in bold)

### Digits

| Hidden layers | λ | Accuracy | Macro-F1 |
|---|---|---|---|
| [16] | 0.0 | 0.9778 ± 0.0138 | 0.9780 ± 0.0136 |
| [32] | 0.0 | 0.9834 ± 0.0128 | 0.9834 ± 0.0128 |
| [64] | 0.0 | 0.9845 ± 0.0128 | 0.9845 ± 0.0126 |
| [32, 16] | 0.0 | 0.9778 ± 0.0140 | 0.9779 ± 0.0138 |
| [32] | 0.1 | 0.9823 ± 0.0151 | 0.9823 ± 0.0150 |
| **[64]** | **0.1** | **0.9845 ± 0.0125** | **0.9846 ± 0.0122** |
| [32, 16] | 0.1 | 0.9800 ± 0.0124 | 0.9801 ± 0.0122 |
| [32] | 1.0 | 0.9740 ± 0.0175 | 0.9741 ± 0.0171 |
| [16] | 1.0 | 0.9689 ± 0.0186 | 0.9692 ± 0.0181 |
| [32] | 3.0 | 0.9562 ± 0.0243 | 0.9567 ± 0.0232 |

### Parkinson's

| Hidden layers | λ | Accuracy | Macro-F1 |
|---|---|---|---|
| [16] | 0.0 | 0.8853 ± 0.0506 | 0.8351 ± 0.0672 |
| [32] | 0.0 | 0.8753 ± 0.0465 | 0.8119 ± 0.0686 |
| [64] | 0.0 | 0.8703 ± 0.0514 | 0.8091 ± 0.0782 |
| **[32, 16]** | **0.0** | **0.8920 ± 0.0479** | **0.8382 ± 0.0768** |
| [32] | 0.1 | 0.8609 ± 0.0530 | 0.7936 ± 0.0682 |
| [64] | 0.1 | 0.8553 ± 0.0633 | 0.7886 ± 0.0747 |
| [32, 16] | 0.1 | 0.8653 ± 0.0455 | 0.7891 ± 0.0770 |
| [32] | 1.0 | 0.8309 ± 0.0714 | 0.7298 ± 0.1119 |
| [16] | 1.0 | 0.8359 ± 0.0672 | 0.7360 ± 0.1050 |
| [32] | 3.0 | 0.7912 ± 0.0779 | 0.5859 ± 0.1645 |

### Rice

| Hidden layers | λ | Accuracy | Macro-F1 |
|---|---|---|---|
| **[16]** | **0.0** | **0.9231 ± 0.0134** | **0.9216 ± 0.0137** |
| [32] | 0.0 | 0.9226 ± 0.0122 | 0.9211 ± 0.0125 |
| [64] | 0.0 | 0.9228 ± 0.0121 | 0.9214 ± 0.0124 |
| [32, 16] | 0.0 | 0.9231 ± 0.0131 | 0.9216 ± 0.0135 |
| [32] | 0.1 | 0.9165 ± 0.0132 | 0.9150 ± 0.0136 |
| [64] | 0.1 | 0.9160 ± 0.0122 | 0.9145 ± 0.0126 |
| [32, 16] | 0.1 | 0.9144 ± 0.0136 | 0.9129 ± 0.0139 |
| [32] | 1.0 | 0.9031 ± 0.0256 | 0.9013 ± 0.0266 |
| [16] | 1.0 | 0.9050 ± 0.0227 | 0.9033 ± 0.0236 |
| [32] | 3.0 | 0.8879 ± 0.0452 | 0.8851 ± 0.0484 |

### Credit Approval

| Hidden layers | λ | Accuracy | Macro-F1 |
|---|---|---|---|
| [16] | 0.0 | 0.8423 ± 0.0404 | 0.8395 ± 0.0404 |
| [32] | 0.0 | 0.8365 ± 0.0569 | 0.8344 ± 0.0574 |
| [64] | 0.0 | 0.8255 ± 0.0444 | 0.8232 ± 0.0446 |
| [32, 16] | 0.0 | 0.8319 ± 0.0489 | 0.8295 ± 0.0496 |
| [32] | 0.1 | 0.8289 ± 0.0632 | 0.8260 ± 0.0638 |
| [64] | 0.1 | 0.8301 ± 0.0475 | 0.8272 ± 0.0483 |
| [32, 16] | 0.1 | 0.8318 ± 0.0542 | 0.8294 ± 0.0549 |
| [32] | 1.0 | 0.8575 ± 0.0383 | 0.8556 ± 0.0394 |
| **[16]** | **1.0** | **0.8590 ± 0.0401** | **0.8572 ± 0.0411** |
| [32] | 3.0 | 0.8544 ± 0.0501 | 0.8515 ± 0.0525 |

## Learning curves

`results/figures/nn_learning_curve_<dataset>.png`: for the best config, fresh
networks are trained on the first n (shuffled) training examples of each fold
and J is measured on that fold's held-out examples; the line is the mean over
the 10 folds, the band ±1 std. The plotted J is the unregularized
cross-entropy: the regularized J divides the weight penalty by the small
held-out fold size (≈65 for Credit), so with λ > 0 the penalty grows with the
weights and hides prediction quality. (The regularized values are still saved
in `results/metrics/nn_learning_curve_<dataset>.csv`.)

## Interpretation (draft)

- **Digits** (best: [64], λ = 0.1, ≈98.5%). Width matters most: 16 → 32 → 64
  hidden units each help, because 64 inputs and 10 classes need enough hidden
  features. Adding a second layer ([32, 16]) did not help: the narrow 16-unit
  layer becomes a bottleneck for 10 outputs. Small λ = 0.1 is neutral to
  slightly helpful; λ ≥ 1 underfits (95.6% at λ = 3). The learning curve
  falls steeply (J ≈ 3.4 at n = 10 → 0.5 at n ≈ 200) and keeps
  decreasing slowly to ≈0.15 at the full training set, so more data would
  still help a little.
- **Parkinson's** (best: [32, 16], λ = 0, 89.2% acc, 0.838 macro-F1). The
  gap between accuracy and macro-F1 comes from the class imbalance
  (147 Parkinson's vs 48 healthy): the network gets the majority class right
  far more often than the minority. Any regularization hurts, and λ = 3
  drives macro-F1 down to 0.59 because the shrunken weights push the network
  toward always predicting the majority class. With only ~175 training
  examples the fold-to-fold std is large (±0.07–0.08), so differences between
  the top configs are within noise. The learning curve trends downward over
  the whole range (J ≈ 1.1 → ≈0.3) with no clear plateau, and it is noisy
  near the end: more data would likely still help.
- **Rice** (best: [16], λ = 0, ≈92.3%). All λ = 0 architectures are within
  0.1% of each other: with only 7 features the boundary is simple, so
  capacity does not matter. Regularization only hurts. The learning curve
  flattens after ≈700 examples at J ≈ 0.19, so the remaining ~8% error is
  overlap between the two species in feature space, not lack of data.
- **Credit** (best: [16], λ = 1.0, ≈85.9%). The only dataset where strong
  regularization helps (+1.7% over the best λ = 0 config); λ = 3 is worse
  again, so λ = 1 is the peak of the sweep. Wider unregularized networks
  do worse ([64] λ=0 is the lowest at 82.6%): 68 inputs, many of them sparse
  one-hot columns, with only ~590 training rows lets the network memorize
  rare categories. The curve drops fast to J ≈ 0.4 by n ≈ 60 and is
  noisy but roughly flat afterwards, consistent with a small set of
  informative attributes.

## EC3 ensemble status

`src/ensemble.py` + `experiments/run_ensemble.py` are done: each member is
trained on its own bootstrap sample of the training fold (scaling fitted on
that bootstrap), and the prediction is a majority vote. Ties (only possible
on Digits) go to the earliest member in the list, which is the NN. Waiting on
`src/random_forest.py` (Person B) and `src/knn.py` (Person C) with
`train_model(X_train, y_train, params, n_classes, seed)`, plus their best
params per dataset in `member_params()`.

`--nn-smoke` (three NNs) was run only to test the pipeline. Those results are
not for the report.
