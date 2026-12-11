# CS 589 Final Project --- Team Work Split and Task Checklist

**Course:** COMPSCI 589 --- Fall 2026\
**Group size:** 3 students\
**Submission deadline:** December 15, 2026 at 11:55 PM Eastern Time\
**Repository:** https://github.com/Aviral1303/CS-589-Final-Project

> **How to use this plan:** Replace `Person A`, `Person B`, and
> `Person C` with the three group members' names and GitHub usernames.
> This is the proposed work split. If an algorithm implementation
> belongs to a different group member than the person assigned below,
> record the actual implementation owner in the report and adjust the
> code ownership accordingly.

------------------------------------------------------------------------

## 1. Project scope

### Required datasets

The project requires experiments on these four datasets:

  ------------------------------------------------------------------------
  Dataset          Task                    Input features Target
  ---------------- ---------------- --------------------- ----------------
  Hand-Written     Multiclass                64 numerical Digit 0--9
  Digits           classification                         

  Parkinson's      Binary                    22 numerical Diagnosis
  Disease          classification                         

  Rice Grains      Binary                     7 numerical Cammeo /
                   classification                         Osmancik

  Credit Approval  Binary                 6 numerical + 9 Approval /
                   classification             categorical rejection
  ------------------------------------------------------------------------

### Algorithms

The group will evaluate the following three algorithms on all four
required datasets:

1.  **Neural Network** --- required algorithm 1.
2.  **Random Forest** --- required algorithm 2.
3.  **k-Nearest Neighbors (k-NN)** --- additional algorithm for Extra
    Credit Question 1 (EC1).

The group will also implement and evaluate:

4.  **Extra Trees** --- a non-trivial randomized tree-ensemble variant
    for Extra Credit Question 4 (EC4).

### Extra-credit plan

  -----------------------------------------------------------------------
  Extra credit            Planned work            Evaluation scope
  ----------------------- ----------------------- -----------------------
  EC1 --- Additional      Evaluate k-NN as the    All four required
  algorithm               third algorithm         datasets

  EC2 --- New challenging Add the UCI             Evaluate multiple
  dataset                 Contraceptive Method    algorithms; the plan is
                          Choice (CMC) dataset,   to use NN, Random
                          subject to checking     Forest, and k-NN
                          that the downloaded     
                          version meets the       
                          assignment criteria     

  EC3 --- Ensemble        Combine Neural Network, All four required
                          Random Forest, and k-NN datasets
                          using bootstrap         
                          training and majority   
                          voting                  

  EC4 --- New algorithm   Implement Extra Trees   All four required
  variant                 by modifying the        datasets
                          tree-splitting          
                          procedure to introduce  
                          randomized candidate    
                          thresholds              
  -----------------------------------------------------------------------

**EC2 dataset check:** The proposed CMC dataset should be checked before
experiments begin to confirm that the downloaded file contains both
numerical and categorical input features, more than two target classes,
and a usable target column. If the downloaded version does not satisfy
the assignment's criteria, the group must select another qualifying
dataset.

**EC4 implementation check:** Extra Trees must contain a meaningful
algorithmic change, not just a different Random Forest hyperparameter
setting. The implementation should introduce random candidate split
thresholds and select among those candidates using the chosen impurity
criterion. The group should confirm that this is sufficiently
non-trivial for the assignment; ask the instructor if there is any
doubt.

------------------------------------------------------------------------

## 2. Requirements that apply to the experiments

For each algorithm/dataset combination, the responsible person must:

-   Evaluate the model using **stratified 10-fold cross-validation**.
-   Report **accuracy and F1-score**.
-   Test **at least six distinct hyperparameter configurations**.
-   Identify the best-performing configuration and report its
    hyperparameters.
-   Save the results for every configuration and fold.
-   Produce relevant graphs/learning curves and briefly interpret them.
-   Explain why the algorithm is appropriate or useful to test on that
    dataset.
-   State whose semester implementation was used.

### Consistent evaluation rules

The group must agree on these rules before running the full experiments:

1.  Use the same stratified folds for all algorithms on a given dataset,
    wherever practical, so comparisons are fair.
2.  Fix and record random seeds for reproducibility.
3.  Fit preprocessing steps using only the training portion of each
    fold. Do not calculate scaling parameters, encodings, or other
    learned preprocessing from the validation fold.
4.  Use the same F1 definition for all algorithms and datasets.
    **Macro-F1 is the proposed choice**, particularly because the
    Parkinson's dataset is imbalanced. Clearly state the definition in
    the report.
5.  Save fold-level metrics, then report the mean and standard deviation
    across the ten folds.
6.  Keep a record of the exact hyperparameter configurations tested and
    how the best configuration was selected.
7.  Do not use machine-learning-specific libraries or prebuilt ML
    algorithms. The assignment permits libraries such as NumPy and
    Matplotlib, but not implementations from scikit-learn, TensorFlow,
    PyTorch, or similar ML libraries. Use the group's own semester
    implementations. If unsure whether a library is permitted, check
    with the instructor.

### Suggested initial hyperparameter grids

These are starting points. Before running experiments, confirm that each
parameter is supported by the existing implementation and adjust the
values if needed. Each algorithm must still have at least six distinct
configurations.

  -----------------------------------------------------------------------
  Algorithm                           Suggested six configurations
  ----------------------------------- -----------------------------------
  Neural Network                      Hidden-layer sizes 16, 32, and 64,
                                      each tested with two regularization
                                      settings (for example, 0 and 0.001)

  Random Forest                       Six values for the number of trees,
                                      for example 10, 25, 50, 75, 100,
                                      and 150

  k-NN                                k = 1, 3, 5, 7, 9, and 11

  Extra Trees                         Three numbers of trees crossed with
                                      two candidate-feature settings
  -----------------------------------------------------------------------

Do not use a configuration that the existing implementation does not
support. Record any other parameters that must be held fixed, such as
learning rate, distance metric, maximum tree depth, or stopping
criterion.

------------------------------------------------------------------------

## 3. Individual work assignments

## Person A --- Neural Network and EC3 ensemble lead

**Primary ownership:** Neural Network experiments\
**Extra-credit ownership:** EC3 ensemble integration

### A. Neural Network --- required algorithm

-   [ ] Locate the Neural Network implementation developed during the
    semester.
-   [ ] Confirm that the implementation can be imported and run from the
    project repository.
-   [ ] Document the original implementation owner.
-   [ ] Create or adapt a consistent experiment runner for the Neural
    Network.
-   [ ] Run Neural Network experiments on Digits.
-   [ ] Run Neural Network experiments on Parkinson's.
-   [ ] Run Neural Network experiments on Rice.
-   [ ] Run Neural Network experiments on Credit Approval.
-   [ ] Run Neural Network experiments on the EC2 CMC dataset.
-   [ ] Test at least six hyperparameter configurations on each dataset.
-   [ ] Use the agreed stratified 10-fold cross-validation splits.
-   [ ] Save accuracy and F1-score for every fold and configuration.
-   [ ] Identify the best configuration for each dataset.
-   [ ] Generate the required Neural Network learning curves, including
    cost (J) versus the number of training instances where supported by
    the implementation.
-   [ ] Briefly interpret the learning curves and explain notable
    results.
-   [ ] Write the Neural Network methodology, hyperparameter table,
    results, graphs, and discussion for the report.

### B. EC3 --- ensemble integration lead

The ensemble combines the group's Neural Network, Random Forest, and
k-NN models.

-   [ ] Agree on a common model interface with Persons B and C.
-   [ ] Implement the ensemble orchestration and majority-voting logic.
-   [ ] Ensure that each of the three algorithms is trained on its own
    bootstrap sample drawn only from the current training fold.
-   [ ] Ensure that no validation-fold examples enter any bootstrap
    sample or training process.
-   [ ] Obtain predictions from all three models for each validation
    example.
-   [ ] Combine predictions using majority voting.
-   [ ] Implement and document a deterministic tie-breaking rule.
-   [ ] Evaluate the ensemble using stratified 10-fold cross-validation
    on all four required datasets.
-   [ ] Report accuracy and F1-score.
-   [ ] Compare ensemble performance with the individual NN, Random
    Forest, and k-NN results.
-   [ ] Write the EC3 implementation description, evaluation results,
    and comparison in the report.

**Important:** Person A leads integration, but Persons B and C must
provide working model adapters and help test the ensemble with their
algorithms.

------------------------------------------------------------------------

## Person B --- Random Forest and EC4 Extra Trees

**Primary ownership:** Random Forest experiments\
**Extra-credit ownership:** EC4 Extra Trees implementation and
evaluation

### A. Random Forest --- required algorithm

-   [ ] Locate the Random Forest implementation developed during the
    semester.
-   [ ] Confirm that the implementation can be imported and run from the
    project repository.
-   [ ] Document the original implementation owner.
-   [ ] Create or adapt a consistent experiment runner for Random
    Forest.
-   [ ] Run Random Forest experiments on Digits.
-   [ ] Run Random Forest experiments on Parkinson's.
-   [ ] Run Random Forest experiments on Rice.
-   [ ] Run Random Forest experiments on Credit Approval.
-   [ ] Run Random Forest experiments on the EC2 CMC dataset.
-   [ ] Test at least six hyperparameter configurations on each dataset.
-   [ ] Use the agreed stratified 10-fold cross-validation splits.
-   [ ] Save accuracy and F1-score for every fold and configuration.
-   [ ] Identify the best configuration for each dataset.
-   [ ] Generate relevant graphs, including performance versus the
    number of trees.
-   [ ] Briefly interpret the graphs and explain notable results.
-   [ ] Write the Random Forest methodology, hyperparameter table,
    results, graphs, and discussion for the report.

### B. EC4 --- Extra Trees

-   [ ] Review the group's existing decision-tree and Random Forest
    code.
-   [ ] Design the Extra Trees split-selection change before coding.
-   [ ] Implement randomized candidate split thresholds.
-   [ ] Select the best split among the randomized candidates using the
    chosen impurity criterion.
-   [ ] Reuse existing tree components where appropriate, while keeping
    the Extra Trees split procedure meaningfully different.
-   [ ] Test the implementation on small synthetic examples before
    running full experiments.
-   [ ] Add an experiment runner for Extra Trees.
-   [ ] Evaluate Extra Trees on Digits.
-   [ ] Evaluate Extra Trees on Parkinson's.
-   [ ] Evaluate Extra Trees on Rice.
-   [ ] Evaluate Extra Trees on Credit Approval.
-   [ ] Test at least six hyperparameter configurations per dataset.
-   [ ] Use the agreed stratified 10-fold cross-validation splits.
-   [ ] Save fold-level accuracy and F1-score.
-   [ ] Identify the best configuration for each dataset.
-   [ ] Generate relevant performance graphs.
-   [ ] Compare Extra Trees with Random Forest.
-   [ ] Write the EC4 algorithm description, explanation of the
    non-trivial change, results, graphs, and discussion in the report.

### C. Shared preprocessing contribution

-   [ ] Lead the implementation of the shared preprocessing utilities,
    coordinating with Persons A and C.
-   [ ] Support numerical feature scaling.
-   [ ] Support one-hot encoding of categorical features.
-   [ ] Ensure preprocessing is fitted only on each fold's training
    data.
-   [ ] Add tests for categorical and numerical preprocessing.
-   [ ] Document the preprocessing choices for the report.

------------------------------------------------------------------------

## Person C --- k-NN, EC1, EC2 dataset, and results coordination

**Primary ownership:** k-NN experiments\
**Extra-credit ownership:** EC1 and EC2 dataset coordination\
**Coordination ownership:** Cross-validation/results organization and
final comparison tables

### A. k-NN --- EC1 additional algorithm

-   [ ] Locate the k-NN implementation developed during the semester.
-   [ ] Confirm that the implementation can be imported and run from the
    project repository.
-   [ ] Document the original implementation owner.
-   [ ] Create or adapt a consistent experiment runner for k-NN.
-   [ ] Run k-NN experiments on Digits.
-   [ ] Run k-NN experiments on Parkinson's.
-   [ ] Run k-NN experiments on Rice.
-   [ ] Run k-NN experiments on Credit Approval.
-   [ ] Run k-NN experiments on the EC2 CMC dataset.
-   [ ] Test at least six values/configurations of k or other supported
    k-NN hyperparameters on each dataset.
-   [ ] Use the agreed stratified 10-fold cross-validation splits.
-   [ ] Save accuracy and F1-score for every fold and configuration.
-   [ ] Identify the best configuration for each dataset.
-   [ ] Generate relevant graphs, including performance versus k.
-   [ ] Briefly interpret the graphs and explain notable results.
-   [ ] Write the k-NN methodology, hyperparameter table, results,
    graphs, and discussion for the report.
-   [ ] Clearly identify k-NN as the additional algorithm for EC1 and
    report its results on all four required datasets.

### B. EC2 --- new challenging dataset

-   [ ] Obtain the proposed UCI Contraceptive Method Choice (CMC)
    dataset.
-   [ ] Verify that the downloaded dataset has both numerical and
    categorical input attributes.
-   [ ] Verify that the target has more than two classes.
-   [ ] Check the file for missing values, unusual encodings, and
    target-column issues.
-   [ ] Document the dataset source and provide the source link in the
    report.
-   [ ] Add the dataset to the repository in the agreed data location,
    subject to any repository size constraints.
-   [ ] Coordinate preprocessing with Person B.
-   [ ] Confirm that all three algorithms can process the dataset.
-   [ ] Coordinate experiments on CMC: Person A runs Neural Network,
    Person B runs Random Forest, and Person C runs k-NN.
-   [ ] Collect and organize the CMC results.
-   [ ] Write the dataset description and EC2 discussion for the report.

### C. Shared evaluation and results coordination

-   [ ] Coordinate the shared stratified 10-fold split generation with
    Persons A and B.
-   [ ] Ensure all algorithms use the same fold definitions for each
    dataset.
-   [ ] Maintain the agreed random seeds and experiment naming
    conventions.
-   [ ] Create or maintain a consistent results-file format.
-   [ ] Collect each person's fold-level results.
-   [ ] Calculate mean and standard deviation for accuracy and F1-score
    across folds.
-   [ ] Build the final comparison table for all algorithms and all four
    required datasets.
-   [ ] Ensure the table highlights the highest accuracy and highest
    F1-score for each dataset, as required.
-   [ ] Include the Extra Trees and ensemble results in the comparison
    where appropriate.
-   [ ] Check that every table value can be traced back to a saved
    experiment result.

------------------------------------------------------------------------

## 4. Shared responsibilities --- all three people

These tasks are not owned by just one person. All group members must
contribute.

### Before experiments

-   [ ] Share and inspect the semester implementations for Neural
    Network, Random Forest, and k-NN.
-   [ ] Confirm which person's implementation is used for each
    algorithm.
-   [ ] Agree on the model interface and data formats.
-   [ ] Agree on preprocessing, metrics, random seeds, and
    cross-validation folds.
-   [ ] Check that all code complies with the assignment's library
    restrictions.
-   [ ] Review the proposed EC2 dataset before committing to it.
-   [ ] Confirm that the repository can be run by all three members.

### During experiments

-   [ ] Review at least one other member's code.
-   [ ] Check that no validation-fold information leaks into training or
    preprocessing.
-   [ ] Verify that every algorithm has at least six configurations per
    dataset.
-   [ ] Verify that all ten folds are evaluated.
-   [ ] Check for unexpected errors, class-label mismatches, and invalid
    predictions.
-   [ ] Save experiment settings, seeds, fold results, and summary
    metrics.
-   [ ] Communicate blockers early rather than waiting until the final
    day.

### Report and submission

-   [ ] Each person writes and checks their assigned report sections.
-   [ ] Each person checks the correctness of their own tables, graphs,
    and interpretations.
-   [ ] All three people proofread the complete report.
-   [ ] Verify that all four required datasets are covered by the
    required algorithms.
-   [ ] Verify that EC1, EC2, EC3, and EC4 are clearly identified in red
    in the report.
-   [ ] Verify that every extra-credit task includes its description and
    corresponding results.
-   [ ] Include instructions for running the source code.
-   [ ] Create the source-code ZIP for the Gradescope programming
    submission.
-   [ ] Create the final PDF report and mark the answers through the
    Gradescope interface.
-   [ ] Add all three students to both the code submission and the
    report submission on Gradescope.

------------------------------------------------------------------------

## 5. Shared code interface and integration rules

To make the ensemble and experiment runners work consistently, all three
algorithm implementations should expose a common interface where
practical.

Suggested interface:

``` python
model = train_model(X_train, y_train, hyperparameters)
predictions = model.predict(X_test)
```

For the ensemble, also provide probabilities if the existing
implementation supports them:

``` python
probabilities = model.predict_proba(X_test)
```

If an algorithm does not naturally support `predict_proba`, it must
still provide class predictions for majority voting.

### Cross-validation rules

-   Generate stratified folds once per dataset and reuse those fold
    assignments across algorithms.
-   For each fold, separate training and validation data before
    preprocessing or model fitting.
-   Fit all learned preprocessing only on the training data.
-   For EC3, bootstrap only from the training portion of the fold.
-   Evaluate predictions only on the held-out validation portion.
-   Store the fold number, random seed, algorithm, dataset,
    hyperparameters, accuracy, and F1-score.

### Suggested results format

A single CSV or equivalent structured file should contain one row per
fold/configuration:

  ------------------------------------------------------------------------------------------
  dataset   algorithm        configuration          fold    accuracy    f1_score        seed
  --------- ---------------- --------------- ----------- ----------- ----------- -----------
  digits    neural_network   config_1                  1         ...         ...         ...

  digits    neural_network   config_1                  2         ...         ...         ...

  digits    random_forest    config_1                  1         ...         ...         ...
  ------------------------------------------------------------------------------------------

Keep the raw fold-level results. Do not save only the mean, because the
group may need to verify or regenerate the final tables.

------------------------------------------------------------------------

## 6. Graphs and report deliverables

### Required algorithm graphs

The assignment gives eight graphs as the minimum when two algorithms are
evaluated on each of the four datasets. Since this group plans to
evaluate three algorithms, the target is at least **12 relevant graphs
for the three core algorithms**:

  Algorithm          Digits   Parkinson's   Rice   Credit Approval
  ---------------- -------- ------------- ------ -----------------
  Neural Network          1             1      1                 1
  Random Forest           1             1      1                 1
  k-NN                    1             1      1                 1

Suggested graph types:

-   **Neural Network:** cost (J) versus number of training instances;
    use the best hyperparameter setting.
-   **Random Forest:** performance versus number of trees; use the best
    setting for other hyperparameters.
-   **k-NN:** performance versus k; show how the selected value affects
    accuracy and F1-score.

Also produce relevant graphs for Extra Trees and, where useful, the
ensemble. Include EC2 dataset graphs if they help explain the
fifth-dataset experiments.

### Report sections

The report should contain:

1.  Introduction and project objective.
2.  Dataset descriptions and preprocessing.
3.  Evaluation methodology:
    -   Stratified 10-fold cross-validation.
    -   Accuracy and F1-score definitions.
    -   Hyperparameter tuning approach.
    -   Random seeds and reproducibility.
4.  Neural Network:
    -   Implementation owner.
    -   Hyperparameters tested.
    -   Results tables.
    -   Graphs and interpretation.
5.  Random Forest:
    -   Implementation owner.
    -   Hyperparameters tested.
    -   Results tables.
    -   Graphs and interpretation.
6.  k-NN:
    -   Implementation owner.
    -   Hyperparameters tested.
    -   Results tables.
    -   Graphs and interpretation.
7.  Overall comparison table for the four required datasets.
8.  Extra Credit Question 1 --- k-NN as the additional algorithm.
9.  Extra Credit Question 2 --- new dataset and results.
10. Extra Credit Question 3 --- ensemble implementation and results.
11. Extra Credit Question 4 --- Extra Trees implementation and results.
12. Conclusion.
13. Instructions for running the source code.

### Final comparison table

Include accuracy and F1-score for every evaluated algorithm on each of
the four required datasets. Highlight the highest accuracy and highest
F1-score for each dataset, as required by the assignment.

The report must clearly identify the specific extra-credit questions
being attempted **in red**. Each extra-credit section must describe the
work performed and present the corresponding results.

------------------------------------------------------------------------

## 7. GitHub repository organization

Suggested structure:

``` text
CS-589-Final-Project/
│
├── Final_Project_CMPSCI_589_Fall2026_Supporting_Files/
│   ├── digits.csv
│   ├── parkinsons.csv
│   ├── rice.csv
│   ├── credit_approval.csv
│   └── table_results.tgn
│
├── data/
│   └── cmc.csv
│
├── src/
│   ├── preprocessing.py
│   ├── cross_validation.py
│   ├── metrics.py
│   ├── neural_network.py
│   ├── random_forest.py
│   ├── knn.py
│   ├── extra_trees.py
│   └── ensemble.py
│
├── experiments/
│   ├── run_neural_network.py
│   ├── run_random_forest.py
│   ├── run_knn.py
│   ├── run_extra_trees.py
│   └── run_ensemble.py
│
├── results/
│   ├── metrics/
│   └── figures/
│
├── report/
│   └── main.tex
│
├── README.md
└── .gitignore
```

Adjust this structure to fit the existing semester implementations. Do
not duplicate or unnecessarily rewrite working code just to match the
suggested filenames.

### Branch and pull-request workflow

-   Each person works on a separate feature branch.
-   Keep commits focused and descriptive.
-   Open pull requests into `main`.
-   Have another group member review changes before merging.
-   Do not have multiple people independently editing the same
    experiment file.
-   Keep `main` runnable and avoid committing temporary files, large
    generated artifacts, or unnecessary local environments.
-   Keep the README updated with setup instructions, run commands, and a
    description of the results directory.

------------------------------------------------------------------------

## 8. Work schedule

The deadline is December 15, 2026 at 11:55 PM ET. The assignment does
not permit free late days, so the group should aim to finish before the
final evening.

  -----------------------------------------------------------------------
  Date                    Main objective          Deliverables
  ----------------------- ----------------------- -----------------------
  December 11             Setup and integration   Confirm ownership;
                                                  gather semester code;
                                                  agree on interfaces,
                                                  folds, metrics, and
                                                  preprocessing; validate
                                                  EC2 dataset

  December 12             Core experiments        Run NN, Random Forest,
                                                  and k-NN on the four
                                                  required datasets;
                                                  complete EC1; save
                                                  results and begin
                                                  graphs

  December 13             EC2 and EC3             Run all three core
                                                  algorithms on the fifth
                                                  dataset; implement and
                                                  evaluate the ensemble
                                                  on all four required
                                                  datasets; begin report

  December 14             EC4 and report          Finish Extra Trees
                          completion              experiments; complete
                                                  graphs, comparison
                                                  tables, and report
                                                  sections

  December 15             Final audit and         Verify results and
                          submission              code; test run
                                                  instructions; generate
                                                  PDF and ZIP; submit
                                                  both on Gradescope
                                                  before 11:55 PM ET
  -----------------------------------------------------------------------

**Do not wait until December 15 to combine the report or code.**
Integrate continuously as experiments finish.

------------------------------------------------------------------------

## 9. Final completion checklist

Use this checklist before submitting.

### Core requirements

-   [ ] Neural Network evaluated on all four required datasets.
-   [ ] Random Forest evaluated on all four required datasets.
-   [ ] At least six configurations tested for every core
    algorithm/dataset combination.
-   [ ] Stratified 10-fold cross-validation used.
-   [ ] Accuracy and F1-score reported.
-   [ ] Best hyperparameters identified for each algorithm/dataset
    combination.
-   [ ] At least 12 relevant graphs prepared for the three core
    algorithms.
-   [ ] Graphs briefly interpreted.
-   [ ] Final comparison table completed, with highest metric values
    highlighted.
-   [ ] Implementation owner identified for every algorithm.

### Extra credit

-   [ ] **EC1:** k-NN evaluated on all four required datasets.
-   [ ] **EC2:** New dataset verified to meet the assignment's challenge
    criteria and evaluated using multiple algorithms.
-   [ ] **EC3:** Ensemble uses bootstrap training and majority voting,
    and is evaluated on all four required datasets.
-   [ ] **EC4:** Extra Trees implemented as a meaningful algorithm
    variant and evaluated on all four required datasets.
-   [ ] Each EC task is identified in red in the report.
-   [ ] Each EC task includes its description and corresponding results.

### Submission

-   [ ] Source code includes all required files.
-   [ ] README includes setup and run instructions.
-   [ ] Code runs without prohibited ML libraries.
-   [ ] Final PDF is complete and readable.
-   [ ] Source code ZIP is complete.
-   [ ] All three group members are added to both Gradescope
    submissions.
-   [ ] Both submissions are completed before December 15, 2026 at 11:55
    PM ET.

------------------------------------------------------------------------

## 10. Team ownership summary

Fill in the actual names and usernames before sharing the plan.

  --------------------------------------------------------------------------------------------
  Person                                 Main algorithm    Extra-credit      Additional
                                                           ownership         responsibility
  -------------------------------------- ----------------- ----------------- -----------------
  Person A:                              Neural Network    EC3 ensemble      NN graphs,
  \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_                     integration       analysis, and
                                                                             report section

  Person B:                              Random Forest     EC4 Extra Trees   Shared
  \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_                                       preprocessing and
                                                                             report section

  Person C:                              k-NN              EC1 and EC2       CV/results
  \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_                     coordination      coordination,
                                                                             final comparison
                                                                             table, and report
                                                                             section
  --------------------------------------------------------------------------------------------

**All three people share responsibility for reviewing the code,
validating the results, proofreading the report, and completing the
final submission.**
