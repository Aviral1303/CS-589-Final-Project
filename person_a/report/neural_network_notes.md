# Neural Network — draft report section (Aviral Poddar)

Numbers below come from `results/metrics/nn_<dataset>_summary.csv`
(run `python person_a/experiments/run_neural_network.py`). Draft text, edit
before it goes into `main.tex`.

## Implementation and setup

- **Implementation owner:** Aviral Poddar. All the code is from Aviral's HW4:
  - `src/neural_network.py` is HW4 `nn.py`
  - `src/data.py` is HW4 `data.py`
  - `experiments/run_neural_network.py` combines HW4 `experiments.py` and
    `learning_curve.py`
- **Changes made for the final project:**
  - **Multiclass output.** `predict()` takes the argmax when there are several
    output neurons, and `labels_to_Y()` builds one-hot targets. So Digits uses
    10 sigmoid outputs and CMC uses 3. The binary datasets keep HW4's single
    output neuron, thresholded at 0.5.
  - **New CSVs.** The loader handles the Parkinson's label column
    (`Diagnosis`) and maps every label set to 0..C−1 in sorted order:
    Cammeo/Osmancik → 0/1 and CMC's 1/2/3 → 0/1/2.
  - **Credit's attr11 is numerical.** It is named `attr11_cat`, but it is an
    integer count from 0 to 67. The assignment says Credit has 6 numerical and
    9 categorical attributes, which only adds up if attr11 is numerical, and
    k-NN treats it the same way.
  - **Mini-batch fix in `train()`.** If the last mini-batch of an epoch would
    be smaller than half a batch, it is merged into the batch before it. In
    HW4, n = 225 for example gave 7 batches of 32 plus a batch of 1. That
    single example got a full α = 1 step every epoch, and sometimes this
    knocked the weights into a bad region: 2 of 5 runs at n = 225 on Credit
    ended with test J ≈ 1.9 instead of ≈0.33.
  - **Metrics and folds.** F1 is macro-F1: HW4's tp/fp/fn F1 computed for
    every class and then averaged. CV uses 10 folds instead of 5, with seed
    589, and these are the same folds the other algorithms use.
- **Model.** Sigmoid units, cross-entropy cost J with an L2 penalty
  λ/(2n)·Σθ². Bias weights are not regularized. Weights start uniformly in
  [−1, 1].
- **Training.** Mini-batch gradient descent with the same settings for every
  config: α = 1.0, batch size 32, 300 epochs.
- **Preprocessing.**
  - Numerical inputs are min-max scaled, with min and max taken from the
    training folds only.
  - Categorical attributes are one-hot encoded: Credit goes from 15
    attributes to 46 inputs, CMC from 9 to 24. The list of possible
    categories comes from the whole file. That is only the set of values,
    not a statistic fitted on the data.
- **Choosing the best config.** It is the one with the highest mean macro-F1.
  The grid is 12 configs: hidden layer sizes crossed with λ, where λ goes up
  to 10. The best λ on every dataset has a worse λ on each side, so none of
  the winners sits at the edge of the grid.

**Why we tried a neural network on each dataset:**
- **Digits** has 64 correlated pixel inputs, and a hidden layer can learn
  stroke features from them.
- **Rice and Parkinson's** are all-numerical, so a smooth nonlinear boundary
  should help.
- **Credit and CMC** test how the network handles inputs that are mostly
  one-hot.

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
| [32, 16] | 0.1 | 0.9795 ± 0.0142 | 0.9795 ± 0.0142 |
| [32] | 1.0 | 0.9728 ± 0.0191 | 0.9731 ± 0.0186 |
| [16] | 1.0 | 0.9739 ± 0.0165 | 0.9739 ± 0.0164 |
| [32] | 3.0 | 0.9589 ± 0.0206 | 0.9588 ± 0.0204 |
| [32] | 5.0 | 0.9489 ± 0.0231 | 0.9486 ± 0.0230 |
| [32] | 10.0 | 0.9266 ± 0.0249 | 0.9261 ± 0.0252 |

### Parkinson's

| Hidden layers | λ | Accuracy | Macro-F1 |
|---|---|---|---|
| [16] | 0.0 | 0.8601 ± 0.0506 | 0.7963 ± 0.0696 |
| [32] | 0.0 | 0.8753 ± 0.0605 | 0.8164 ± 0.0848 |
| [64] | 0.0 | 0.8703 ± 0.0463 | 0.8102 ± 0.0626 |
| **[32, 16]** | **0.0** | **0.8767 ± 0.0465** | **0.8190 ± 0.0719** |
| [32] | 0.1 | 0.8551 ± 0.0642 | 0.7870 ± 0.0854 |
| [64] | 0.1 | 0.8498 ± 0.0665 | 0.7816 ± 0.0830 |
| [32, 16] | 0.1 | 0.8712 ± 0.0484 | 0.7951 ± 0.0831 |
| [32] | 1.0 | 0.8567 ± 0.0547 | 0.7531 ± 0.1087 |
| [16] | 1.0 | 0.8565 ± 0.0605 | 0.7536 ± 0.1141 |
| [32] | 3.0 | 0.7692 ± 0.0324 | 0.4790 ± 0.1020 |
| [32] | 5.0 | 0.7542 ± 0.0124 | 0.4299 ± 0.0040 |
| [32] | 10.0 | 0.7542 ± 0.0124 | 0.4299 ± 0.0040 |

### Rice

| Hidden layers | λ | Accuracy | Macro-F1 |
|---|---|---|---|
| [16] | 0.0 | 0.9270 ± 0.0138 | 0.9253 ± 0.0143 |
| [32] | 0.0 | 0.9281 ± 0.0137 | 0.9263 ± 0.0142 |
| **[64]** | **0.0** | **0.9283 ± 0.0134** | **0.9266 ± 0.0139** |
| [32, 16] | 0.0 | 0.9262 ± 0.0141 | 0.9245 ± 0.0146 |
| [32] | 0.1 | 0.9262 ± 0.0148 | 0.9244 ± 0.0154 |
| [64] | 0.1 | 0.9268 ± 0.0152 | 0.9250 ± 0.0158 |
| [32, 16] | 0.1 | 0.9268 ± 0.0143 | 0.9249 ± 0.0149 |
| [32] | 1.0 | 0.9260 ± 0.0173 | 0.9240 ± 0.0181 |
| [16] | 1.0 | 0.9270 ± 0.0173 | 0.9251 ± 0.0181 |
| [32] | 3.0 | 0.9270 ± 0.0192 | 0.9250 ± 0.0203 |
| [32] | 5.0 | 0.9244 ± 0.0194 | 0.9222 ± 0.0205 |
| [32] | 10.0 | 0.9228 ± 0.0204 | 0.9204 ± 0.0218 |

### Credit Approval

| Hidden layers | λ | Accuracy | Macro-F1 |
|---|---|---|---|
| [16] | 0.0 | 0.8516 ± 0.0446 | 0.8496 ± 0.0452 |
| [32] | 0.0 | 0.8517 ± 0.0379 | 0.8500 ± 0.0382 |
| [64] | 0.0 | 0.8362 ± 0.0286 | 0.8338 ± 0.0294 |
| [32, 16] | 0.0 | 0.8547 ± 0.0230 | 0.8527 ± 0.0238 |
| [32] | 0.1 | 0.8532 ± 0.0498 | 0.8515 ± 0.0503 |
| [64] | 0.1 | 0.8499 ± 0.0374 | 0.8476 ± 0.0389 |
| [32, 16] | 0.1 | 0.8455 ± 0.0398 | 0.8432 ± 0.0411 |
| [32] | 1.0 | 0.8560 ± 0.0376 | 0.8550 ± 0.0380 |
| [16] | 1.0 | 0.8606 ± 0.0413 | 0.8596 ± 0.0417 |
| [32] | 3.0 | 0.8652 ± 0.0325 | 0.8646 ± 0.0327 |
| **[32]** | **5.0** | **0.8683 ± 0.0304** | **0.8678 ± 0.0305** |
| [32] | 10.0 | 0.8638 ± 0.0311 | 0.8630 ± 0.0315 |

### CMC (EC2)

| Hidden layers | λ | Accuracy | Macro-F1 |
|---|---|---|---|
| [16] | 0.0 | 0.5160 ± 0.0228 | 0.4912 ± 0.0331 |
| **[32]** | **0.0** | **0.5147 ± 0.0392** | **0.4943 ± 0.0419** |
| [64] | 0.0 | 0.5140 ± 0.0573 | 0.4885 ± 0.0605 |
| [32, 16] | 0.0 | 0.5016 ± 0.0556 | 0.4840 ± 0.0603 |
| [32] | 0.1 | 0.5167 ± 0.0416 | 0.4878 ± 0.0498 |
| [64] | 0.1 | 0.5187 ± 0.0358 | 0.4887 ± 0.0434 |
| [32, 16] | 0.1 | 0.5051 ± 0.0338 | 0.4841 ± 0.0386 |
| [32] | 1.0 | 0.5201 ± 0.0342 | 0.4677 ± 0.0618 |
| [16] | 1.0 | 0.5296 ± 0.0312 | 0.4807 ± 0.0581 |
| [32] | 3.0 | 0.4800 ± 0.0331 | 0.4124 ± 0.0604 |
| [32] | 5.0 | 0.4691 ± 0.0229 | 0.3881 ± 0.0581 |
| [32] | 10.0 | 0.4386 ± 0.0339 | 0.3048 ± 0.0706 |

## Learning curves

`results/figures/nn_learning_curve_<dataset>.png` follows the HW4 method,
using the best config for each dataset:
- Fold 1 is the test set. The other 9 folds are the training set, shuffled
  once.
- For each n, a fresh network is trained on the first n training examples
  and J is measured on the test set.
- Each point is the average of 5 runs with different seeds, so one unlucky
  initialization doesn't show up as a spike. There are about 30 points per
  curve.

The plotted J leaves out the regularization term, and the y-axis label says
so. The penalty in `cost()` divides by the test-set size, so with λ > 0 it
grows with the weights and hides how good the predictions are. This matters
most for Credit, where λ = 5.

## Interpretation (draft)

### Digits (best: [64], λ = 0.1, 98.3%)

- Wider single layers are slightly better: 0.9785 for [16] up to 0.9834 for
  [64]. But the differences are within one std (≈0.013), so width barely
  matters as long as λ ≤ 0.1.
- λ = 0 and λ = 0.1 are tied.
- Larger λ underfits steadily: 95.9% at λ = 3 and 92.7% at λ = 10.
- The curve drops from J ≈ 1.16 at n = 50 to ≈0.38 at n = 300, then keeps
  falling slowly to ≈0.16 at the full training set. More data would still
  help a little.

### Parkinson's (best: [32, 16], λ = 0, 87.7% accuracy, 0.819 macro-F1)

- Macro-F1 is well below accuracy because of the class imbalance (147
  Parkinson's vs 48 healthy): the minority class gets the lower F1.
- Regularization hurts. At λ = 3 the network has nearly collapsed (F1 0.48).
  At λ = 5 and λ = 10 it always predicts "Parkinson's": accuracy is 0.754,
  which is exactly 147/195, and macro-F1 is 0.43. This is the clearest example of why
  the group picks configs by macro-F1 and not accuracy.
- With about 175 training examples the fold-to-fold std is large (±0.06–0.08
  on F1), so the top λ = 0 configs are within noise of each other.
- **Learning curve.**
  - Each test fold has only 20 examples.
  - The first points (n = 5–10) aren't meaningful.
  - After that, J sits around 0.4–0.5 until n ≈ 100, then falls to ≈0.18 at
    the full training set without flattening. The network is still
    data-limited here.

### Rice (best: [64], λ = 0, 92.8%)

- Every config with λ ≤ 5 is within 0.5% of the others (0.922–0.927 F1).
  With only 7 features the boundary is simple, so neither capacity nor
  regularization matters much.
- The curve is close to its floor already at n ≈ 500 (J ≈ 0.165). It wobbles
  between 0.16 and 0.19 after that and ends at 0.163.
- The remaining ~7% error is the two species overlapping in feature space,
  not a lack of data. k-NN levels off at about the same accuracy (0.93).

### Credit (best: [32], λ = 5, 86.8%)

- This is the only dataset where strong regularization clearly helps:
  - F1 rises from 0.850 at λ = 0 to 0.868 at λ = 5 for [32]
  - it falls again at λ = 10 (0.863), so λ = 5 is the peak
  - the widest unregularized network, [64] with λ = 0, is the worst at 0.834
- The reason is the input shape. There are 46 inputs, 40 of them sparse
  one-hot columns, and only about 590 training rows, so an unregularized
  network can memorize rare categories.
- The curve falls smoothly from J ≈ 0.70 at n = 15 to ≈0.35 at n ≈ 300, then
  flattens around 0.32–0.36.

## CMC — EC2 dataset (best: [32], λ = 0, 51.5% accuracy, 0.494 macro-F1)

- CMC is by far the hardest dataset for the NN as well. Always predicting
  "no use" would give 0.427 accuracy, and the best NN gets 0.515.
- **Regularization.** Any regularization lowers macro-F1. At λ = 1,
  accuracy goes up slightly (0.530 for [16]) while F1 drops (0.481): the
  network leans toward the biggest class. Recall for "no use" goes from 0.60
  to 0.71, while recall for "long-term", the smallest class, drops from 0.41
  to 0.33.
- **Learning curve.**
  - J is still clearly decreasing at the full training set: from ≈3.9 at
    n = 40 down to ≈2.4 at n = 1320. More data would help.
  - J stays high in absolute terms. With 3 sigmoid outputs and heavily
    overlapping classes, the network is confidently wrong on many test
    examples. Person C found 62 attribute combinations that appear in the
    file with more than one label.
- **Comparison with k-NN.**
  - k-NN does better on CMC: 0.547 accuracy / 0.520 macro-F1 at k = 33,
    against 0.515 / 0.494 for the NN.
  - Two reasons explain this. First, k-NN's best setting uses unscaled
    features, which lets wife's age and number of children dominate the
    distance. Those two attributes seem to carry most of the signal.
  - Second, the NN gets min-max scaled inputs, where those two attributes
    count the same as each of the 22 one-hot columns. With this much class
    overlap, a big-k majority vote is also a more stable estimate than a
    network trained by gradient descent on 1,300 rows.

## EC3 ensemble (NN + Random Forest + k-NN)

Setup:
- Code is `src/ensemble.py` and `experiments/run_ensemble.py`. Results are in
  `results/metrics/ensemble_folds.csv` (ensemble rows plus one row per member per fold).
- Same 10 stratified folds as everything else (seed 589), on the 4 required datasets.
- Each member is trained on its own bootstrap sample of the training fold, with
  min-max scaling fitted on that bootstrap. So the members see different data,
  like bagging but with different algorithms.
- Prediction is a plain majority vote. If all 3 disagree (only possible on
  Digits) we take the NN's vote since it is first in the list.
- Each member uses its best setting for that dataset:
  - NN: best config from `nn_<dataset>_summary.csv`
  - Random Forest (Aryaman's code): digits ntree 50 / min size 1, parkinsons 100 / 10,
    rice 50 / 20, credit 50 / 1
  - k-NN (Soham's code): best k under min-max scaling, digits 3, parkinsons 1,
    rice 49, credit 7

Results (mean over 10 folds, accuracy / macro-F1). The member columns are the
members inside the ensemble, so they are trained on bootstraps:

| Dataset | Ensemble | NN member | RF member | k-NN member |
|---|---|---|---|---|
| Digits | 0.9828 / 0.9828 | 0.9756 / 0.9757 | 0.9694 / 0.9694 | 0.9844 / 0.9844 |
| Parkinson's | 0.9370 / 0.9089 | 0.8542 / 0.8085 | 0.9062 / 0.8685 | 0.9439 / 0.9274 |
| Rice | 0.9255 / 0.9238 | 0.9268 / 0.9252 | 0.9255 / 0.9239 | 0.9220 / 0.9202 |
| Credit | 0.8638 / 0.8627 | 0.8623 / 0.8609 | 0.8621 / 0.8601 | 0.8423 / 0.8407 |

What we see:
- The ensemble is only the best on Credit, and only by a little (~0.002 F1).
  On the other 3 it lands between its best and worst member.
- Digits and Parkinson's: k-NN is clearly the strongest member, and the other
  two sometimes outvote it when they are both wrong, so the vote pulls it down.
  On Parkinson's the NN member is much weaker (0.81 F1), which hurts the most.
- Rice: all three members are within ~0.005 of each other and make mostly the
  same mistakes (the two rice classes overlap), so voting can't fix much.
- Credit: the errors are less correlated (k-NN is worse but wrong on different
  rows), which is when majority voting actually helps.
- Compared to the full-data single algorithms, the ensemble never beats the
  best one (k-NN on Digits 0.9900, Parkinson's 0.9488, Credit 0.8718; RF on Rice
  0.9263). Part of that is the bootstrap: each member only sees ~63% unique
  training rows, so every member is a bit weaker than its full-data version.
- So for these datasets, combining 3 different algorithms with a simple vote
  wasn't worth it. It would probably need weighted voting or members that are
  closer in accuracy.
