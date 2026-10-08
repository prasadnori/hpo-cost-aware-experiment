# Extended cost-aware HPO experiment
python3 experiment_extended.py <digits|breast_cancer|synthetic> [n_seeds]   # writes results_<dataset>.json
python3 analyze.py                                                         # reads results_*.json, writes out/ (figures, tables.json)
Seeds 42,1..9; 30 trials; 3-fold CV; Random Forest; one thread per process.
Requires: numpy, scipy, scikit-learn 1.8.0, optuna, matplotlib.
Absolute times come from a shared 2-core Xeon VM with two runs in parallel; compare methods only with each other.
