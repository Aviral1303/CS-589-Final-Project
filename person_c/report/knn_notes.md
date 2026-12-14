# k-NN results and notes for the report (Person C)

Implementation: Soham Sinha's HW1 k-NN. Numbers come from `python person_c/experiments/run_knn.py`
(it prints the mean ± std of every setting) and the fold-level files in `results/metrics/`.

## Methodology

- **Stratified 10-fold CV.** Each class is shuffled separately and dealt out into 10 folds, so every
  fold has the same class proportions as the full dataset (Parkinson's folds have 4–5 healthy / 14–15
  Parkinson's, Rice folds have 163 / 218, and so on). Seed 589. This gives exactly the same folds as
  Person A's `stratified_folds(y, 10, 589)` (I checked fold by fold), so all of our algorithms are
  tested on the same splits.
- **No leakage.** For each fold the scaling statistics (min/max or mean/std) and the one-hot
  categories are computed from the 9 training folds only, then applied to the held-out fold.
- **Preprocessing.**
  - Numerical attributes are scaled; which scaling to use is a hyperparameter.
  - Categorical attributes (Credit, CMC) are one-hot encoded as 0/1.
  - Credit's `attr11_cat` is treated as numerical. It's an integer count (0–67, 23 distinct values),
    and the assignment says the dataset has 6 numerical + 9 categorical attributes, which only adds
    up if attr11 is numerical.
  - Distance: Euclidean on the processed features.
- **Metrics.** Accuracy, and macro-F1: the F1 of each class (one-vs-rest) averaged with equal
  weight. Macro-F1 is the group's shared definition. It matters for Parkinson's, where 75% of the
  rows are class 1. We report mean ± std over the 10 folds, where std is the population std
  (`np.std`), same as Person A.
- **Hyperparameters.** 78 settings per dataset (the assignment asks for at least 6):
  - k = 1, 3, 5, …, 51 (26 values; odd, so binary votes can't tie)
  - scaling of numerical features: none / min-max / z-score

  The tables below show 11 of the k values for the best scaling, plus the best k for each scaling.
  Every fold of every setting is in `results/metrics/knn_<dataset>_folds.csv`.
- **Choosing the best setting.** The highest mean macro-F1 over the 10 folds, the same rule Person A
  uses.
- **Graphs.** These follow HW1's accuracy-vs-k graphs: for the best scaling, test accuracy, test
  macro-F1 and training accuracy against k, with ±1 std error bars over the 10 folds. Training
  accuracy means classifying the training folds with themselves (each point is its own nearest
  neighbor, as in HW1), so it shows where small k is overfitting.

## Summary — best k-NN setting per dataset (EC1 + EC2)

| Dataset | Best k | Scaling | Accuracy | Macro-F1 |
|---|---|---|---|---|
| Digits | 3 | no scaling | 0.9900 ± 0.0048 | 0.9900 ± 0.0048 |
| Parkinson's | 1 | min-max | 0.9589 ± 0.0385 | 0.9488 ± 0.0461 |
| Rice | 25 | z-score | 0.9302 ± 0.0149 | 0.9286 ± 0.0152 |
| Credit Approval | 7 | min-max | 0.8730 ± 0.0317 | 0.8718 ± 0.0316 |
| CMC (EC2) | 33 | no scaling | 0.5472 ± 0.0307 | 0.5201 ± 0.0385 |

**Why k-NN.** k-NN has no training phase and makes no assumption about how the classes are shaped,
so it's a good third algorithm to compare against the NN and RF.
- It suits Digits well: images of the same digit have similar pixel values, so they sit close
  together.
- It also suits Parkinson's and Rice, which are small or medium datasets with only numerical
  features.
- Credit and CMC test how k-NN handles mixed data. Once the categorical attributes are one-hot
  encoded, the distance has to balance 0/1 columns against scaled numbers, and that is exactly what
  the scaling hyperparameter changes.

---

## Digits (k-NN, Soham Sinha's HW1 implementation)

Scaling: no scaling (best for this dataset). Best setting in bold.

| k | Accuracy | Macro-F1 | Training accuracy |
|---|---|---|---|
| 1 | 0.9878 ± 0.0064 | 0.9878 ± 0.0063 | 1.0000 ± 0.0000 |
| **3** | **0.9900 ± 0.0048** | **0.9900 ± 0.0048** | **0.9934 ± 0.0012** |
| 5 | 0.9877 ± 0.0054 | 0.9876 ± 0.0054 | 0.9916 ± 0.0006 |
| 7 | 0.9844 ± 0.0064 | 0.9843 ± 0.0064 | 0.9905 ± 0.0007 |
| 9 | 0.9850 ± 0.0082 | 0.9849 ± 0.0082 | 0.9890 ± 0.0013 |
| 11 | 0.9845 ± 0.0101 | 0.9843 ± 0.0101 | 0.9885 ± 0.0014 |
| 15 | 0.9800 ± 0.0112 | 0.9800 ± 0.0110 | 0.9863 ± 0.0009 |
| 21 | 0.9756 ± 0.0095 | 0.9754 ± 0.0093 | 0.9810 ± 0.0013 |
| 31 | 0.9661 ± 0.0120 | 0.9658 ± 0.0120 | 0.9712 ± 0.0028 |
| 41 | 0.9628 ± 0.0148 | 0.9624 ± 0.0148 | 0.9648 ± 0.0019 |
| 51 | 0.9540 ± 0.0203 | 0.9536 ± 0.0201 | 0.9591 ± 0.0024 |

| Scaling | Best k | Accuracy | Macro-F1 |
|---|---|---|---|
| no scaling | 3 | 0.9900 ± 0.0048 | 0.9900 ± 0.0048 |
| min-max | 3 | 0.9894 ± 0.0046 | 0.9894 ± 0.0046 |
| z-score | 3 | 0.9782 ± 0.0065 | 0.9782 ± 0.0066 |

![digits](../results/figures/knn_digits.png)

- Digits is the easiest dataset for k-NN: 99.0% accuracy at k = 3.
- Small k works best, and both metrics drop steadily as k grows. The 10 classes are well separated
  in pixel space, so the closest 1–5 images are almost always the same digit. With larger k the
  neighborhood starts to include similar-looking digits (e.g. 3/8/9).
- k = 1 has 100% training accuracy but still 98.8% test accuracy, so there's very little label
  noise to overfit to.
- Accuracy and macro-F1 are almost the same because the classes are balanced (174–183 per digit).
- All pixels are already on the same 0–16 scale, so no scaling and min-max are nearly identical.
- z-score is clearly worse (97.8%). Border pixels are almost always 0, so their std is tiny, and
  z-score blows up any small difference in them until those mostly meaningless pixels dominate the
  distance.

## Parkinson's (k-NN, Soham Sinha's HW1 implementation)

Scaling: min-max (best for this dataset). Best setting in bold.

| k | Accuracy | Macro-F1 | Training accuracy |
|---|---|---|---|
| **1** | **0.9589 ± 0.0385** | **0.9488 ± 0.0461** | **1.0000 ± 0.0000** |
| 3 | 0.9323 ± 0.0352 | 0.9061 ± 0.0541 | 0.9772 ± 0.0037 |
| 5 | 0.9123 ± 0.0336 | 0.8776 ± 0.0543 | 0.9618 ± 0.0085 |
| 7 | 0.9167 ± 0.0645 | 0.8751 ± 0.1120 | 0.9436 ± 0.0083 |
| 9 | 0.9173 ± 0.0608 | 0.8699 ± 0.1120 | 0.9390 ± 0.0106 |
| 11 | 0.8873 ± 0.0796 | 0.8172 ± 0.1412 | 0.9196 ± 0.0166 |
| 15 | 0.8451 ± 0.0680 | 0.7488 ± 0.1134 | 0.8849 ± 0.0237 |
| 21 | 0.8362 ± 0.0368 | 0.6944 ± 0.0850 | 0.8387 ± 0.0120 |
| 31 | 0.8312 ± 0.0307 | 0.6840 ± 0.0714 | 0.8359 ± 0.0152 |
| 41 | 0.8101 ± 0.0327 | 0.6166 ± 0.1072 | 0.8199 ± 0.0279 |
| 51 | 0.7951 ± 0.0300 | 0.5722 ± 0.1000 | 0.7948 ± 0.0265 |

| Scaling | Best k | Accuracy | Macro-F1 |
|---|---|---|---|
| no scaling | 3 | 0.8614 ± 0.0505 | 0.8084 ± 0.0650 |
| min-max | 1 | 0.9589 ± 0.0385 | 0.9488 ± 0.0461 |
| z-score | 1 | 0.9534 ± 0.0361 | 0.9399 ± 0.0439 |

![parkinsons](../results/figures/knn_parkinsons.png)

**k.** Performance is best at k = 1 and gets worse as k grows. F1 falls much faster than accuracy:
- Only 48 of the 195 recordings are healthy (class 0). With a big k the healthy minority gets
  outvoted and almost everything is predicted as Parkinson's.
- At k = 51, accuracy (0.795) is close to the 0.754 you'd get by always predicting class 1, while
  macro-F1 has dropped to 0.57.
- This is why we used macro-F1 to pick the setting: accuracy alone hides this.

**Why k = 1 does so well.** The dataset has about 6 recordings per person (195 recordings from 31
people). The CV splits rows, not people, so the nearest neighbor of a test recording is usually
another recording of the same person. This probably makes the result a bit optimistic compared with
classifying a completely new person.

**Variance.** Each test fold only has 20 rows, so one mistake moves the fold accuracy by 5%. That's
why the error bars are so wide.

**Scaling.** It matters a lot here: without it, the frequency attributes (~90–590 Hz) swamp the
jitter attributes (~0.00001–0.0003), and F1 drops to 0.81.

## Rice (k-NN, Soham Sinha's HW1 implementation)

Scaling: z-score (best for this dataset). Best setting in bold.

| k | Accuracy | Macro-F1 | Training accuracy |
|---|---|---|---|
| 1 | 0.8861 ± 0.0246 | 0.8838 ± 0.0249 | 1.0000 ± 0.0000 |
| 3 | 0.9060 ± 0.0178 | 0.9040 ± 0.0182 | 0.9406 ± 0.0018 |
| 5 | 0.9160 ± 0.0157 | 0.9142 ± 0.0161 | 0.9349 ± 0.0027 |
| 7 | 0.9231 ± 0.0166 | 0.9214 ± 0.0170 | 0.9355 ± 0.0030 |
| 9 | 0.9249 ± 0.0147 | 0.9232 ± 0.0151 | 0.9342 ± 0.0018 |
| 11 | 0.9276 ± 0.0157 | 0.9259 ± 0.0161 | 0.9327 ± 0.0021 |
| 15 | 0.9283 ± 0.0157 | 0.9267 ± 0.0161 | 0.9321 ± 0.0016 |
| 21 | 0.9289 ± 0.0146 | 0.9272 ± 0.0150 | 0.9324 ± 0.0019 |
| **25** | **0.9302 ± 0.0149** | **0.9286 ± 0.0152** | **0.9323 ± 0.0019** |
| 31 | 0.9291 ± 0.0151 | 0.9275 ± 0.0154 | 0.9308 ± 0.0018 |
| 41 | 0.9260 ± 0.0163 | 0.9243 ± 0.0167 | 0.9295 ± 0.0019 |
| 51 | 0.9270 ± 0.0156 | 0.9254 ± 0.0159 | 0.9288 ± 0.0020 |

| Scaling | Best k | Accuracy | Macro-F1 |
|---|---|---|---|
| no scaling | 3 | 0.8856 ± 0.0209 | 0.8824 ± 0.0215 |
| min-max | 49 | 0.9294 ± 0.0176 | 0.9278 ± 0.0180 |
| z-score | 25 | 0.9302 ± 0.0149 | 0.9286 ± 0.0152 |

![rice](../results/figures/knn_rice.png)

- Rice is the opposite of Parkinson's: k = 1 is the worst setting (100% training accuracy but 88.6%
  test accuracy, which is clear overfitting).
- Performance climbs until k ≈ 11–25 and then stays flat at ~0.93. At that point training and test
  accuracy are almost the same.
- The two species overlap in these 7 shape features, so around 7% of the grains are on the "wrong"
  side no matter what. With 3,400 training grains, a larger k averages over enough neighbors to
  smooth out that noisy boundary.
- Anything between k = 11 and 51 is within about one std of the best, so the exact best k (25) isn't
  very meaningful.
- Without scaling, attr1 and attr6 (the two area features, ~7,500–19,000) completely dominate
  attr5 and attr7 (~0.5–0.95), and accuracy drops to 0.886. Min-max and z-score end up essentially tied.

## Credit Approval (k-NN, Soham Sinha's HW1 implementation)

Scaling: min-max (best for this dataset). Best setting in bold.

| k | Accuracy | Macro-F1 | Training accuracy |
|---|---|---|---|
| 1 | 0.8119 ± 0.0372 | 0.8095 ± 0.0366 | 1.0000 ± 0.0000 |
| 3 | 0.8593 ± 0.0437 | 0.8579 ± 0.0438 | 0.9119 ± 0.0041 |
| 5 | 0.8715 ± 0.0366 | 0.8702 ± 0.0367 | 0.8957 ± 0.0040 |
| **7** | **0.8730 ± 0.0317** | **0.8718 ± 0.0316** | **0.8904 ± 0.0031** |
| 9 | 0.8669 ± 0.0416 | 0.8656 ± 0.0414 | 0.8862 ± 0.0068 |
| 11 | 0.8701 ± 0.0409 | 0.8690 ± 0.0407 | 0.8845 ± 0.0068 |
| 15 | 0.8639 ± 0.0445 | 0.8626 ± 0.0446 | 0.8821 ± 0.0080 |
| 21 | 0.8668 ± 0.0372 | 0.8656 ± 0.0371 | 0.8683 ± 0.0036 |
| 31 | 0.8653 ± 0.0356 | 0.8639 ± 0.0357 | 0.8736 ± 0.0051 |
| 41 | 0.8668 ± 0.0454 | 0.8652 ± 0.0458 | 0.8748 ± 0.0067 |
| 51 | 0.8684 ± 0.0450 | 0.8672 ± 0.0452 | 0.8722 ± 0.0066 |

| Scaling | Best k | Accuracy | Macro-F1 |
|---|---|---|---|
| no scaling | 5 | 0.6924 ± 0.0558 | 0.6826 ± 0.0572 |
| min-max | 7 | 0.8730 ± 0.0317 | 0.8718 ± 0.0316 |
| z-score | 9 | 0.8669 ± 0.0378 | 0.8650 ± 0.0380 |

![credit](../results/figures/knn_credit.png)

**Preprocessing.** Credit has mixed data: 6 numerical attributes, and 9 categorical ones that become
40 one-hot columns. With no scaling, attr15 (values up to 100,000) and attr14 (up to 2,000) decide
almost every distance, and accuracy is only 0.69.

**Scaling.** Min-max is the best choice because it puts the numerical attributes on the same 0–1
range as the one-hot columns. A category mismatch and a full-range numerical difference then count
about the same.
- Several of the numerical attributes are very skewed (most values near 0 with a few huge ones).
  Min-max squashes them toward 0, so they don't overpower the categorical attributes.
- z-score instead turns the outliers into values of 10+ std.

**k.** k = 1 overfits (0.81). Results level off at ~0.86–0.87 from k = 5 onward, and anything from
k = 5 to 51 is within one std of the best. Like Rice, this is a noisy binary problem where
averaging over several neighbors helps.

---

## EC1 — k-NN as an additional algorithm

<span style="color:red">**Extra Credit Question 1.**</span> Besides the two required algorithms
(Person A's Neural Network and Person B's Random Forest), we evaluated k-NN on all four required
datasets:
- implementation: Soham Sinha's HW1 k-NN, extended to multiclass
- same stratified 10-fold CV folds as the NN and RF
- 78 hyperparameter settings per dataset
- one graph per dataset (above)

The results are in the four sections above and in the summary table.

## EC2 — new dataset: Contraceptive Method Choice (CMC)

<span style="color:red">**Extra Credit Question 2.**</span>

**Source.** UCI Machine Learning Repository, *Contraceptive Method Choice*
(https://archive.ics.uci.edu/dataset/30/contraceptive+method+choice, file `cmc.data`). It comes from
the 1987 National Indonesia Contraceptive Prevalence Survey. The task is to predict a married
woman's current contraceptive method from her demographic and socio-economic attributes.

**Why it qualifies as "challenging".** The assignment requires both categorical and numerical
attributes and more than two classes. I checked the downloaded file:
- **1473 instances**, 9 attributes, no missing values, no unusual encodings (every value is an
  integer).
- **Numerical (2):** wife's age (16–49), number of children ever born (0–16).
- **Categorical (7):**
  - wife's education (1–4), husband's education (1–4)
  - husband's occupation (1–4), standard-of-living index (1–4)
  - binary: wife's religion, wife now working, media exposure
- **3 classes:** 1 = no use (629), 2 = long-term (333), 3 = short-term (511). These are mapped to
  0/1/2.

**File.** `data/cmc.csv` is the original `cmc.data` with a header row added. Column names use the
same `_num` / `_cat` suffix convention as the course's credit file. Categorical columns are one-hot
encoded, which gives 24 features after encoding.

**k-NN results (Soham Sinha's HW1 implementation).** Scaling: no scaling (best for this dataset).
Best setting in bold.

| k | Accuracy | Macro-F1 | Training accuracy |
|---|---|---|---|
| 1 | 0.4400 ± 0.0411 | 0.4179 ± 0.0457 | 0.9555 ± 0.0018 |
| 3 | 0.4820 ± 0.0367 | 0.4575 ± 0.0388 | 0.7824 ± 0.0024 |
| 5 | 0.5017 ± 0.0255 | 0.4778 ± 0.0285 | 0.7413 ± 0.0063 |
| 7 | 0.5085 ± 0.0242 | 0.4849 ± 0.0255 | 0.6928 ± 0.0039 |
| 9 | 0.5269 ± 0.0292 | 0.5043 ± 0.0325 | 0.6726 ± 0.0049 |
| 11 | 0.5200 ± 0.0249 | 0.4941 ± 0.0288 | 0.6597 ± 0.0047 |
| 15 | 0.5349 ± 0.0329 | 0.5096 ± 0.0383 | 0.6427 ± 0.0051 |
| 21 | 0.5356 ± 0.0258 | 0.5108 ± 0.0277 | 0.6250 ± 0.0058 |
| 31 | 0.5438 ± 0.0395 | 0.5179 ± 0.0437 | 0.6053 ± 0.0062 |
| **33** | **0.5472 ± 0.0307** | **0.5201 ± 0.0385** | **0.6041 ± 0.0063** |
| 41 | 0.5343 ± 0.0289 | 0.5032 ± 0.0327 | 0.5872 ± 0.0072 |
| 51 | 0.5316 ± 0.0269 | 0.5004 ± 0.0259 | 0.5708 ± 0.0062 |

| Scaling | Best k | Accuracy | Macro-F1 |
|---|---|---|---|
| no scaling | 33 | 0.5472 ± 0.0307 | 0.5201 ± 0.0385 |
| min-max | 43 | 0.4984 ± 0.0368 | 0.4765 ± 0.0420 |
| z-score | 49 | 0.5377 ± 0.0336 | 0.5186 ± 0.0338 |

![cmc](../results/figures/knn_cmc.png)

**How hard it is.** CMC is by far the hardest dataset. The best k-NN gets 0.547 accuracy / 0.520
macro-F1, compared with 0.427 for always predicting "no use".
- The classes overlap heavily: 62 distinct attribute combinations appear in the file with more than
  one label.
- That's why training accuracy at k = 1 is only 0.956 instead of 1.0. Some training points have an
  identical twin with a different label, and the tie goes to whichever comes first.

**k.** Small k overfits badly (k = 1: 0.96 training vs 0.44 test). Test performance keeps improving
up to k ≈ 30. With this much class overlap, k-NN needs a big neighborhood to estimate the majority
class in a region.

**Scaling.**
- No scaling (0.520) and z-score (0.519) are basically tied; min-max is clearly the worst (0.477).
- With no scaling, age (range ~33) and number of children (range 16) dominate the distance over the
  0/1 one-hot columns. That this works at least as well as z-score suggests these two attributes
  carry a lot of the signal. That makes sense: a woman's age and how many children she has are
  closely tied to whether she uses contraception and which kind.
- Min-max puts those two attributes on the same 0–1 range as each of the 22 one-hot columns, so they
  barely count, and performance drops.

**Ties in distance.** All CMC attributes are small integers, so a test point very often has several
training points at exactly the k-th smallest distance. That happens for about 90% of test points at
k = 33 with no scaling. Like in HW1, the code keeps the k first ones in the sorted order (the stable
sort keeps training-set order for equal distances). To make sure the results don't depend on that
choice, I re-ran CMC with 5 random orderings of the training rows:
- the best macro-F1 stayed between 0.52 and 0.53, with the best k between 25 and 33
- the ranking (no scaling ≈ z-score > min-max) didn't change

So the conclusions above hold. It barely matters on the other datasets: with a different tie order, Parkinson's, Rice and
Credit give exactly the same fold results. On Digits it changes at most 2 predictions in a fold, and
the best setting stays the same.

**Other algorithms on CMC.** EC2 asks for more than one algorithm, so Person A (Aviral Poddar's
Neural Network) and Person B (Aryaman Goenka's Random Forest) also ran on `person_c/data/cmc.csv`,
with the same folds (`stratified_folds(y, 10, 589)`, labels mapped to 0/1/2). Best setting of each:

| Algorithm | Best setting | Accuracy | Macro-F1 |
|---|---|---|---|
| k-NN | k = 33, no scaling | **0.5472 ± 0.0307** | **0.5201 ± 0.0385** |
| Neural Network | [32], λ = 0 | 0.5147 ± 0.0392 | 0.4943 ± 0.0419 |
| Random Forest | ntree 25, min. size 20 | 0.5276 ± 0.0356 | 0.4935 ± 0.0384 |

- k-NN is the best on both metrics. The NN and Random Forest are tied on macro-F1.
- All three are only 9–12 points above always predicting "no use" (0.427). The class overlap limits
  every algorithm, not just k-NN.
- k-NN probably wins because, unscaled, age and number of children dominate its distance. The NN
  gets min-max scaled inputs where those two count the same as each one-hot column, and the trees
  pick from random subsets of the 9 attributes, so they often split on weaker ones.
