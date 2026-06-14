# Cost-Aware Hyperparameter Optimization: Illustrative Experiment

This repository contains the experiment code referenced in the white paper
**"Beyond Accuracy: A Cost-Aware Perspective on Hyperparameter Optimization—A
Survey and Gap Analysis."**

## What this does

Compares three hyperparameter optimization (HPO) strategies on a Random
Forest classifier trained on the scikit-learn **Digits** dataset:

1. **Grid Search** — fixed grid of values, sampled to a budget of 30 trials
2. **Random Search** — 30 randomly sampled configurations
3. **Bayesian Optimization** — Gaussian Process surrogate (Matérn kernel)
   with Expected Improvement acquisition, implemented from scratch using
   `scikit-learn` and `scipy` (no external HPO library required)

For each method, every trial records:
- Cross-validated accuracy (3-fold)
- Wall-clock time taken
- Best score observed so far (cumulative)

The goal is **not** to claim one method is universally better, but to
demonstrate that all three methods reach a near-final performance plateau
within a small fraction of their total allocated budget — a fact that is
invisible under the conventional "best score after N trials" reporting
convention.

## Requirements

```
python >= 3.9
numpy
scipy
scikit-learn
matplotlib
```

Install with:

```bash
pip install numpy scipy scikit-learn matplotlib
```

## Usage

```bash
# Run the experiment (takes ~1-2 minutes on a typical laptop)
python experiment.py

# Generate the Performance-per-Cost Curve figure
python plot_results.py
```

This produces:
- `results.json` — full per-trial history for each method
- `summary.json` — summary statistics (final best score, total time,
  time-to-99%-of-best, best hyperparameters found)
- `hpo_comparison.png` — the two-panel figure used in the paper

## Reproducibility

- Fixed random seed: `42`
- Single-threaded execution (`n_jobs=1`) to ensure wall-clock time is a
  valid, comparable cost proxy across all three methods
- Dataset: `sklearn.datasets.load_digits` (1,797 samples, 10 classes,
  64 features), 75/25 stratified train/test split

## Example results

From a sample run (numbers will vary slightly run-to-run due to timing
noise, though scores are deterministic given the fixed seed):

| Method                | Best CV Acc. (30 trials) | Held-out Test Acc. | Total Time (s) | Time to 99% of Best (s) |
|-----------------------|--------------------------|---------------------|-----------------|---------------------------|
| Grid Search           | 0.9666                   | 0.9733              | 26.95           | 2.97                       |
| Random Search         | 0.9725                   | 0.9578              | 38.23           | 5.77                       |
| Bayesian Opt. (GP-EI) | 0.9748                   | 0.9689              | 34.79           | 5.65                       |

All three methods reach ~99% of their eventual best score within the first
**6 seconds** of search, despite running for 27-38 seconds in total.

## Citation

If you use this code, please cite the accompanying white paper:

> "Beyond Accuracy: A Cost-Aware Perspective on Hyperparameter
> Optimization—A Survey and Gap Analysis."

## License

MIT License — feel free to reuse and adapt.
