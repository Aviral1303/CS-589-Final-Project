CS 589 Final Project - Aviral Poddar, Aryaman Goenka, Soham Sinha

Only needs Python 3 with numpy and matplotlib. Run from this folder:

  python person_a/experiments/run_neural_network.py   (neural network, about 4 min)
  python person_b/experiments/run_random_forest.py    (random forest, about 1.5 min)
  python person_b/experiments/run_extra_trees.py      (EC4 extra trees, about 1.5 min)
  python person_c/experiments/run_knn.py              (EC1 k-NN, about 1.5 min)
  python person_a/experiments/run_ensemble.py         (EC3 ensemble, run it after the neural network)

Each script runs stratified 10-fold cross validation (seed 589, same folds for every
algorithm) on digits, parkinsons, rice, credit and cmc (EC2; extra trees and the ensemble
only run on the first four), prints the mean and std of
accuracy and macro-F1 for every hyperparameter setting and marks the best one. Results go to
results/metrics and graphs to results/figures inside each person's folder.

To run only some datasets, pass their names, e.g.
  python person_c/experiments/run_knn.py rice credit

person_a: neural network (Aviral, HW4) and the EC3 ensemble
person_b: random forest (Aryaman, HW3) and EC4 extra trees
person_c: k-NN (Soham, HW1) and the EC2 dataset, person_c/data/cmc.csv
          (UCI Contraceptive Method Choice, https://archive.ics.uci.edu/dataset/30/contraceptive+method+choice)
