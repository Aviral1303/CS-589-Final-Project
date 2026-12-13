# EC4 - Extra Trees experiments. Same folds, grid and outputs as the Random
# Forest (see run_random_forest.py), only the algorithm changes.
#
#   python person_b/experiments/run_extra_trees.py

import sys

from run_random_forest import main

if __name__ == "__main__":
    main("extra_trees", sys.argv[1:] or ["digits", "parkinsons", "rice", "credit"])
