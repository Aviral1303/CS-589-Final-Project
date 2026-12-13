# Random Forest and Extra Trees — notes for the report (Aryaman Goenka)

Implementation: Aryaman Goenka's HW3 Random Forest (decision tree from HW1, extended in HW3).
Numbers come from `python person_b/experiments/run_random_forest.py` and `run_extra_trees.py`; every
fold of every setting is in `results/metrics/`.

## Methodology

- **Algorithm.** Each tree is trained on a bootstrap sample of the training folds. At every node it
  draws m = √(number of attributes) attributes at random and splits on the one with the highest
  Information Gain. A numerical attribute is split in two at its mean value in the node, a
  categorical attribute gets one branch per value. The forest predicts by majority vote.
- **Changes since HW3.**
  - Labels can have more than two classes (Digits has 10, CMC has 3).
  - Random numbers come from a seeded generator, so runs are reproducible.
  - Attributes that have a single value in a node are no longer drawn as candidates. In HW3, if all
    m candidates happened to be constant, the node became a leaf even though it was not pure. Digits
    has many such pixels (the image borders are almost always 0).
- **Preprocessing.** None is needed, which is one reason to use trees here. A split only compares
  values of one attribute, so scaling changes nothing, and categorical attributes are split by value
  directly instead of being one-hot encoded. Credit's `attr11_cat` is treated as numerical, like in
  the NN and k-NN (6 numerical + 9 categorical). Nothing is fitted on the data before training, so
  nothing can leak from the test fold.
- **Evaluation.** Stratified 10-fold CV with seed 589. The folds are identical to the ones the NN
  and k-NN use (checked against the k-NN folds on all five datasets). We report accuracy and macro-F1 as
  mean ± population std over the 10 folds.
- **Hyperparameters.** 18 settings per dataset:
  - ntree = 1, 5, 10, 25, 50, 100
  - minimum_size_for_split = 1, 10, 20 (a node with fewer instances becomes a leaf; 1 means the
    trees are grown fully)

  Fixed: m = √(number of attributes), no depth limit, Information Gain.
- **Choosing the best setting.** Highest mean macro-F1, the same rule as the NN and k-NN.
- **Graphs.** As in HW3: accuracy and macro-F1 against ntree, for the best minimum size, with ±1 std
  bars over the folds.

## Summary — best Random Forest setting per dataset

| Dataset | ntree | Min. size | Accuracy | Macro-F1 |
|---|---|---|---|---|
| Digits | 50 | 1 | 0.9795 ± 0.0127 | 0.9796 ± 0.0125 |
| Parkinson's | 100 | 10 | 0.9223 ± 0.0358 | 0.8881 ± 0.0519 |
| Rice | 50 | 20 | 0.9278 ± 0.0148 | 0.9263 ± 0.0151 |
| Credit Approval | 50 | 1 | 0.8760 ± 0.0317 | 0.8744 ± 0.0327 |
| CMC (EC2) | 25 | 20 | 0.5276 ± 0.0356 | 0.4935 ± 0.0384 |

**Why Random Forest.** It handles numerical and categorical attributes without any encoding or
scaling, which fits Credit and CMC, and it has few hyperparameters to tune. On Parkinson's (195 rows,
22 attributes) a single tree overfits easily, and averaging many trees is the standard fix. Digits is
the hard case for a tree, since one pixel says little about the digit, so it shows how much the
ensemble adds over a single tree.

In the tables below each cell is accuracy / macro-F1 (mean over 10 folds), and the best setting is
in bold.

---

## Digits (Random Forest, Aryaman Goenka's HW3 implementation)

| ntree | min. size 1 | min. size 10 | min. size 20 |
|---|---|---|---|
| 1 | 0.7769 / 0.7746 | 0.7517 / 0.7490 | 0.7390 / 0.7376 |
| 5 | 0.9100 / 0.9088 | 0.8927 / 0.8916 | 0.8822 / 0.8808 |
| 10 | 0.9566 / 0.9563 | 0.9412 / 0.9407 | 0.9212 / 0.9203 |
| 25 | 0.9722 / 0.9723 | 0.9584 / 0.9581 | 0.9500 / 0.9496 |
| 50 | **0.9795 / 0.9796** | 0.9712 / 0.9711 | 0.9617 / 0.9616 |
| 100 | 0.9784 / 0.9783 | 0.9723 / 0.9721 | 0.9678 / 0.9676 |

![Random Forest on Digits](../results/figures/rf_digits.png)

- This is where the ensemble matters most. A single tree gets 77.7%, 10 trees get 95.7% and 50 trees
  get 98.0%. Each tree sees only 8 of the 64 pixels per split, so single trees are weak but make
  different mistakes, and the vote cancels them.
- The curve is flat after 50 trees (97.8% at 100, well within one std).
- Stopping early hurts at every ntree. The classes are clean, so there is no noise for a minimum
  size to protect against, and the small leaves carry useful detail.

## Parkinson's (Random Forest, Aryaman Goenka's HW3 implementation)

| ntree | min. size 1 | min. size 10 | min. size 20 |
|---|---|---|---|
| 1 | 0.7942 / 0.7270 | 0.7879 / 0.7298 | 0.7845 / 0.7210 |
| 5 | 0.8662 / 0.8217 | 0.8559 / 0.7956 | 0.8762 / 0.8238 |
| 10 | 0.8817 / 0.8376 | 0.8759 / 0.8232 | 0.8811 / 0.8396 |
| 25 | 0.9017 / 0.8561 | 0.9023 / 0.8582 | 0.8865 / 0.8443 |
| 50 | 0.9220 / 0.8852 | 0.9017 / 0.8602 | 0.8920 / 0.8467 |
| 100 | 0.9220 / 0.8839 | **0.9223 / 0.8881** | 0.8714 / 0.8028 |

![Random Forest on Parkinson's](../results/figures/rf_parkinsons.png)

- Accuracy rises from 79% with one tree to 92% with 100.
- Macro-F1 is a few points below accuracy everywhere. 75% of the rows are class 1, and the errors
  fall mostly on the small healthy class, which accuracy hides.
- Minimum sizes 1 and 10 are tied (0.8839 vs 0.8881 at 100 trees, with a std around 0.05). Size 20 is
  worse from 25 trees on: a training fold has only about 43 healthy rows, so a 20-instance limit stops the trees
  before they can separate them.
- The results are noisy because each test fold has 19–20 rows, so one mistake moves accuracy by 5
  points.

## Rice (Random Forest, Aryaman Goenka's HW3 implementation)

| ntree | min. size 1 | min. size 10 | min. size 20 |
|---|---|---|---|
| 1 | 0.8806 / 0.8784 | 0.9003 / 0.8983 | 0.9108 / 0.9090 |
| 5 | 0.9092 / 0.9074 | 0.9189 / 0.9173 | 0.9202 / 0.9185 |
| 10 | 0.9139 / 0.9123 | 0.9213 / 0.9198 | 0.9223 / 0.9208 |
| 25 | 0.9202 / 0.9184 | 0.9247 / 0.9231 | 0.9265 / 0.9249 |
| 50 | 0.9215 / 0.9198 | 0.9220 / 0.9205 | **0.9278 / 0.9263** |
| 100 | 0.9218 / 0.9201 | 0.9244 / 0.9228 | 0.9273 / 0.9258 |

![Random Forest on Rice](../results/figures/rf_rice.png)

- Rice is the opposite of Digits: stopping early helps at every ntree. A fully grown single tree
  gets 88.1%, and one that stops at 20 instances gets 91.1%. The two species overlap, so a tree that
  keeps splitting until its leaves are pure is fitting noise.
- More trees add little, under 2 points from 1 to 50 trees. With 7 attributes and 3 candidates per
  split the trees are similar to each other, so there is less for the vote to average out.
- The NN (92.8%) and k-NN (93.0%) end up at the same place, which suggests about 93% is what these 7
  features allow.

## Credit Approval (Random Forest, Aryaman Goenka's HW3 implementation)

| ntree | min. size 1 | min. size 10 | min. size 20 |
|---|---|---|---|
| 1 | 0.7491 / 0.7470 | 0.7983 / 0.7955 | 0.7841 / 0.7809 |
| 5 | 0.8423 / 0.8402 | 0.8454 / 0.8435 | 0.8515 / 0.8494 |
| 10 | 0.8468 / 0.8443 | 0.8622 / 0.8599 | 0.8516 / 0.8489 |
| 25 | 0.8576 / 0.8558 | 0.8636 / 0.8618 | 0.8559 / 0.8540 |
| 50 | **0.8760 / 0.8744** | 0.8668 / 0.8649 | 0.8590 / 0.8569 |
| 100 | 0.8713 / 0.8698 | 0.8699 / 0.8683 | 0.8576 / 0.8558 |

![Random Forest on Credit](../results/figures/rf_credit.png)

- One fully grown tree gets 74.9%, 50 trees get 87.6%. Most of the gain comes in the first 5 trees.
- From 10 trees on, all three minimum sizes are within about 2 points of each other, and the std
  is 3–4 points, so the choice of minimum size does not really matter here.
- This is the one required dataset where Random Forest is our best single algorithm (NN 86.8%, k-NN
  87.3%), though the gap is inside one std. It is also the one with categorical attributes, which
  the trees use directly while the other two need one-hot encoding.

## CMC — EC2 dataset (Random Forest)

| ntree | min. size 1 | min. size 10 | min. size 20 |
|---|---|---|---|
| 1 | 0.4603 / 0.4363 | 0.4569 / 0.4370 | 0.4542 / 0.4358 |
| 5 | 0.4760 / 0.4486 | 0.4942 / 0.4621 | 0.4779 / 0.4420 |
| 10 | 0.4848 / 0.4577 | 0.5105 / 0.4764 | 0.5045 / 0.4657 |
| 25 | 0.4997 / 0.4741 | 0.5187 / 0.4864 | **0.5276 / 0.4935** |
| 50 | 0.4956 / 0.4689 | 0.5099 / 0.4761 | 0.5269 / 0.4934 |
| 100 | 0.4956 / 0.4726 | 0.5092 / 0.4758 | 0.5255 / 0.4916 |

![Random Forest on CMC](../results/figures/rf_cmc.png)

- CMC is hard for all three algorithms: Random Forest 52.8% / 0.494, NN 51.5% / 0.494, k-NN 54.7% /
  0.520. The largest class is 43% of the rows, so this is better than guessing but not by much.
- Like Rice, the classes overlap and stopping early helps (min. size 20 beats fully grown trees from
  10 trees on).
- Adding trees stops helping after 25. The limit is the data, not the variance of the trees.

---

## EC4 — Extra Trees

**What it is.** Extra Trees (extremely randomized trees, Geurts, Ernst and Wehenkel, 2006) is a
variant of the Random Forest. I implemented it on top of my HW3 tree (`src/extra_trees.py`). Two
things change:

1. **Random thresholds.** For each of the m candidate attributes, the threshold is drawn uniformly
   at random between the smallest and largest value of that attribute in the node, instead of using
   the mean. The node still picks the candidate with the highest Information Gain, so the choice
   among the m random splits is informed, but the cut points themselves are not optimized.
2. **No bootstrap.** Every tree is trained on the whole training set. The random thresholds alone
   make the trees different from each other.

Categorical attributes (Credit only, among the four datasets) are split by value as before, since
there is no threshold to randomize.

The idea is to trade a little more bias per tree (random cut points) for less variance in the vote
(the trees are less correlated), while each tree gets to see every training instance.

**Evaluation.** Same folds, same 18 settings and same selection rule as the Random Forest, on the
four required datasets, so the two can be compared setting by setting.

| Dataset | Extra Trees best (ntree, min. size) | Accuracy | Macro-F1 | Random Forest accuracy | Random Forest macro-F1 |
|---|---|---|---|---|---|
| Digits | 100, 1 | 0.9828 ± 0.0089 | 0.9828 ± 0.0089 | 0.9795 ± 0.0127 | 0.9796 ± 0.0125 |
| Parkinson's | 50, 1 | 0.9381 ± 0.0220 | 0.9123 ± 0.0307 | 0.9223 ± 0.0358 | 0.8881 ± 0.0519 |
| Rice | 50, 20 | 0.9268 ± 0.0154 | 0.9252 ± 0.0157 | 0.9278 ± 0.0148 | 0.9263 ± 0.0151 |
| Credit Approval | 25, 20 | 0.8622 ± 0.0415 | 0.8607 ± 0.0417 | 0.8760 ± 0.0317 | 0.8744 ± 0.0327 |

### Digits (Extra Trees)

| ntree | min. size 1 | min. size 10 | min. size 20 |
|---|---|---|---|
| 1 | 0.8113 / 0.8100 | 0.7925 / 0.7910 | 0.7457 / 0.7455 |
| 5 | 0.9295 / 0.9289 | 0.9193 / 0.9179 | 0.9044 / 0.9026 |
| 10 | 0.9627 / 0.9626 | 0.9533 / 0.9531 | 0.9388 / 0.9382 |
| 25 | 0.9794 / 0.9794 | 0.9739 / 0.9738 | 0.9595 / 0.9591 |
| 50 | 0.9823 / 0.9823 | 0.9773 / 0.9772 | 0.9689 / 0.9686 |
| 100 | **0.9828 / 0.9828** | 0.9784 / 0.9783 | 0.9717 / 0.9717 |

![Extra Trees on Digits](../results/figures/et_digits.png)

### Parkinson's (Extra Trees)

| ntree | min. size 1 | min. size 10 | min. size 20 |
|---|---|---|---|
| 1 | 0.8609 / 0.8114 | 0.8301 / 0.7906 | 0.7787 / 0.7109 |
| 5 | 0.8970 / 0.8578 | 0.8762 / 0.8321 | 0.8745 / 0.8206 |
| 10 | 0.9229 / 0.9043 | 0.9015 / 0.8670 | 0.8598 / 0.8166 |
| 25 | 0.9336 / 0.9055 | 0.9281 / 0.9009 | 0.8709 / 0.8169 |
| 50 | **0.9381 / 0.9123** | 0.9281 / 0.8984 | 0.8864 / 0.8322 |
| 100 | 0.9386 / 0.9104 | 0.9228 / 0.8905 | 0.8975 / 0.8465 |

![Extra Trees on Parkinson's](../results/figures/et_parkinsons.png)

### Rice (Extra Trees)

| ntree | min. size 1 | min. size 10 | min. size 20 |
|---|---|---|---|
| 1 | 0.8871 / 0.8849 | 0.9055 / 0.9035 | 0.9121 / 0.9103 |
| 5 | 0.9063 / 0.9044 | 0.9173 / 0.9155 | 0.9231 / 0.9214 |
| 10 | 0.9097 / 0.9081 | 0.9189 / 0.9174 | 0.9239 / 0.9223 |
| 25 | 0.9165 / 0.9147 | 0.9223 / 0.9206 | 0.9265 / 0.9249 |
| 50 | 0.9178 / 0.9161 | 0.9255 / 0.9238 | **0.9268 / 0.9252** |
| 100 | 0.9197 / 0.9179 | 0.9234 / 0.9217 | 0.9260 / 0.9245 |

![Extra Trees on Rice](../results/figures/et_rice.png)

### Credit Approval (Extra Trees)

| ntree | min. size 1 | min. size 10 | min. size 20 |
|---|---|---|---|
| 1 | 0.8165 / 0.8146 | 0.8377 / 0.8352 | 0.8287 / 0.8269 |
| 5 | 0.8344 / 0.8320 | 0.8467 / 0.8449 | 0.8284 / 0.8267 |
| 10 | 0.8360 / 0.8333 | 0.8514 / 0.8493 | 0.8560 / 0.8536 |
| 25 | 0.8452 / 0.8435 | 0.8606 / 0.8590 | **0.8622 / 0.8607** |
| 50 | 0.8499 / 0.8483 | 0.8606 / 0.8588 | 0.8606 / 0.8586 |
| 100 | 0.8591 / 0.8574 | 0.8576 / 0.8558 | 0.8591 / 0.8573 |

![Extra Trees on Credit](../results/figures/et_credit.png)

### Extra Trees vs Random Forest

- **Digits and Parkinson's: Extra Trees is ahead.** With fully grown trees it beats the Random
  Forest at every ntree on both datasets, by 0.3 points at the best setting on Digits and 1.6 points
  of accuracy (2.4 of macro-F1) on Parkinson's. Both gaps are within one std, so this is a
  consistent tendency and not a proven difference. Its std is also lower on both.
- **Single trees are better too** (Digits 81.1% vs 77.7%, Parkinson's 86.1% vs 79.4%). A likely
  reason is the missing bootstrap: a bootstrap sample leaves out about a third of the training rows,
  and that costs more on a 175-row training set than random thresholds do.
- **Rice: no difference** (92.7% vs 92.8%, same best setting). The species overlap limits both, and
  the minimum size matters more than how the threshold is chosen.
- **Credit: Random Forest is ahead** by 1.4 points, again inside one std. Single Extra Trees are
  still better (81.7% vs 74.9%), but the forest gains less as trees are added. A possible reason is
  that 9 of the 15 attributes are categorical and are split the same way in every tree, and without
  the bootstrap there is little else to make the trees differ.
