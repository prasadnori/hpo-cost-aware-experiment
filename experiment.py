"""
Illustrative experiment for the white paper:
"Beyond Accuracy: A Cost-Aware Perspective on Hyperparameter Optimization"

Goal:
Compare Grid Search, Random Search, and Bayesian Optimization (GP-based)
not only on final validation performance, but on the *performance achieved
per unit of tuning cost* (number of model fits / wall-clock seconds).

Model: RandomForestClassifier
Dataset: sklearn's load_digits (small, fast, multi-class, reproducible)
Hyperparameters tuned: n_estimators, max_depth, min_samples_split, max_features
"""

import time
import json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from scipy.stats import norm

RANDOM_STATE = 42
N_TRIALS = 30          # total budget of model evaluations for each method
CV_FOLDS = 3

# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------
X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
)

# ---------------------------------------------------------------------
# Search space definition
# ---------------------------------------------------------------------
# We encode the search space in a normalized [0,1]^4 cube for BO,
# and map back to actual hyperparameter values.

PARAM_RANGES = {
    "n_estimators": (10, 200),       # int
    "max_depth": (2, 30),            # int
    "min_samples_split": (2, 20),    # int
    "max_features_frac": (0.1, 1.0)  # float -> max_features
}

GRID_VALUES = {
    "n_estimators": [10, 50, 100, 150, 200],
    "max_depth": [2, 8, 15, 22, 30],
    "min_samples_split": [2, 6, 11, 16, 20],
    "max_features_frac": [0.1, 0.3, 0.55, 0.8, 1.0],
}


def decode_params(x):
    """x: array of 4 values in [0,1] -> hyperparameter dict."""
    n_estimators = int(round(
        PARAM_RANGES["n_estimators"][0] +
        x[0] * (PARAM_RANGES["n_estimators"][1] - PARAM_RANGES["n_estimators"][0])
    ))
    max_depth = int(round(
        PARAM_RANGES["max_depth"][0] +
        x[1] * (PARAM_RANGES["max_depth"][1] - PARAM_RANGES["max_depth"][0])
    ))
    min_samples_split = int(round(
        PARAM_RANGES["min_samples_split"][0] +
        x[2] * (PARAM_RANGES["min_samples_split"][1] - PARAM_RANGES["min_samples_split"][0])
    ))
    max_features_frac = (
        PARAM_RANGES["max_features_frac"][0] +
        x[3] * (PARAM_RANGES["max_features_frac"][1] - PARAM_RANGES["max_features_frac"][0])
    )
    return {
        "n_estimators": max(1, n_estimators),
        "max_depth": max(1, max_depth),
        "min_samples_split": max(2, min_samples_split),
        "max_features": max(0.05, min(1.0, max_features_frac)),
    }


def evaluate(params):
    """Train + 3-fold CV, return mean accuracy. Also returns wall time."""
    t0 = time.perf_counter()
    model = RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_split=params["min_samples_split"],
        max_features=params["max_features"],
        random_state=RANDOM_STATE,
        n_jobs=1,  # single-threaded for fair "cost" comparison
    )
    scores = cross_val_score(model, X_train, y_train, cv=CV_FOLDS, scoring="accuracy")
    elapsed = time.perf_counter() - t0
    return float(np.mean(scores)), elapsed


# ---------------------------------------------------------------------
# 1. Grid Search (sample N_TRIALS points from the grid, deterministic order)
# ---------------------------------------------------------------------
def run_grid_search(n_trials):
    import itertools
    combos = list(itertools.product(
        GRID_VALUES["n_estimators"],
        GRID_VALUES["max_depth"],
        GRID_VALUES["min_samples_split"],
        GRID_VALUES["max_features_frac"],
    ))
    # Deterministic subsample to match budget (grid search would normally
    # evaluate all 625 combos; here we cap at N_TRIALS for a fair
    # cost-comparison, simulating an early-stopped/truncated grid run).
    rng = np.random.RandomState(RANDOM_STATE)
    rng.shuffle(combos)
    combos = combos[:n_trials]

    history = []
    cumulative_time = 0.0
    best_so_far = -np.inf
    best_params = None
    for combo in combos:
        params = {
            "n_estimators": combo[0],
            "max_depth": combo[1],
            "min_samples_split": combo[2],
            "max_features": combo[3],
        }
        score, elapsed = evaluate(params)
        cumulative_time += elapsed
        if score > best_so_far:
            best_so_far = score
            best_params = params
        history.append({
            "trial": len(history) + 1,
            "score": score,
            "best_so_far": best_so_far,
            "elapsed": elapsed,
            "cumulative_time": cumulative_time,
            "params": params,
        })
    return history, best_params


# ---------------------------------------------------------------------
# 2. Random Search
# ---------------------------------------------------------------------
def run_random_search(n_trials, seed=RANDOM_STATE):
    rng = np.random.RandomState(seed)
    history = []
    cumulative_time = 0.0
    best_so_far = -np.inf
    best_params = None
    for i in range(n_trials):
        x = rng.uniform(0, 1, size=4)
        params = decode_params(x)
        score, elapsed = evaluate(params)
        cumulative_time += elapsed
        if score > best_so_far:
            best_so_far = score
            best_params = params
        history.append({
            "trial": i + 1,
            "score": score,
            "best_so_far": best_so_far,
            "elapsed": elapsed,
            "cumulative_time": cumulative_time,
            "params": params,
        })
    return history, best_params


# ---------------------------------------------------------------------
# 3. Bayesian Optimization (GP + Expected Improvement)
# ---------------------------------------------------------------------
def expected_improvement(X_cand, gp, y_best, xi=0.01):
    mu, sigma = gp.predict(X_cand, return_std=True)
    sigma = np.maximum(sigma, 1e-9)
    imp = mu - y_best - xi
    Z = imp / sigma
    ei = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
    ei[sigma < 1e-9] = 0.0
    return ei


def run_bayesian_optimization(n_trials, n_init=5, seed=RANDOM_STATE):
    rng = np.random.RandomState(seed)
    history = []
    cumulative_time = 0.0
    best_so_far = -np.inf
    best_params = None

    X_obs = []
    y_obs = []

    kernel = Matern(nu=2.5)
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                   n_restarts_optimizer=2, random_state=seed)

    for i in range(n_trials):
        if i < n_init:
            x = rng.uniform(0, 1, size=4)
        else:
            gp.fit(np.array(X_obs), np.array(y_obs))
            # propose candidates, pick best EI
            candidates = rng.uniform(0, 1, size=(200, 4))
            ei = expected_improvement(candidates, gp, max(y_obs))
            x = candidates[np.argmax(ei)]

        params = decode_params(x)
        score, elapsed = evaluate(params)
        cumulative_time += elapsed
        if score > best_so_far:
            best_so_far = score
            best_params = params

        X_obs.append(x)
        y_obs.append(score)

        history.append({
            "trial": i + 1,
            "score": score,
            "best_so_far": best_so_far,
            "elapsed": elapsed,
            "cumulative_time": cumulative_time,
            "params": params,
        })
    return history, best_params


# ---------------------------------------------------------------------
# Run all three
# ---------------------------------------------------------------------
print("Running Grid Search...")
grid_hist, grid_best_params = run_grid_search(N_TRIALS)

print("Running Random Search...")
random_hist, random_best_params = run_random_search(N_TRIALS)

print("Running Bayesian Optimization...")
bo_hist, bo_best_params = run_bayesian_optimization(N_TRIALS)

results = {
    "grid": grid_hist,
    "random": random_hist,
    "bayesian": bo_hist,
}

with open("results.json", "w") as f:
    json.dump(results, f, indent=2)

# ---------------------------------------------------------------------
# Summary stats for the paper
# ---------------------------------------------------------------------
def summarize(hist, name, best_params):
    final_best = hist[-1]["best_so_far"]
    total_time = hist[-1]["cumulative_time"]
    # trial at which 99% of final best was first reached
    threshold = 0.99 * final_best
    trial_99 = next((h["trial"] for h in hist if h["best_so_far"] >= threshold), None)
    time_99 = next((h["cumulative_time"] for h in hist if h["best_so_far"] >= threshold), None)

    # Final test-set evaluation with best found params
    model = RandomForestClassifier(
        n_estimators=best_params["n_estimators"],
        max_depth=best_params["max_depth"],
        min_samples_split=best_params["min_samples_split"],
        max_features=best_params["max_features"],
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    model.fit(X_train, y_train)
    test_acc = model.score(X_test, y_test)

    print(f"\n{name}")
    print(f"  Best CV accuracy (search budget): {final_best:.4f}")
    print(f"  Held-out test accuracy: {test_acc:.4f}")
    print(f"  Total tuning time ({N_TRIALS} trials): {total_time:.2f} s")
    print(f"  Trials to reach 99% of final best: {trial_99}")
    print(f"  Time to reach 99% of final best: {time_99:.2f} s")
    print(f"  Best params: {best_params}")
    return {
        "final_best_cv": final_best,
        "test_acc": test_acc,
        "total_time": total_time,
        "trial_99": trial_99,
        "time_99": time_99,
        "best_params": best_params,
    }

summary = {}
summary["grid"] = summarize(grid_hist, "Grid Search", grid_best_params)
summary["random"] = summarize(random_hist, "Random Search", random_best_params)
summary["bayesian"] = summarize(bo_hist, "Bayesian Optimization", bo_best_params)

with open("summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nDone. Results saved to results.json and summary.json")
