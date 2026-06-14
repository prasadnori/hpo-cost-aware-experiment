"""
Generates the Performance-per-Cost Curve figure (Fig. 1 in the white paper)
from the results produced by experiment.py.

Usage:
    python experiment.py        # produces results.json, summary.json
    python plot_results.py      # produces hpo_comparison.png
"""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("results.json") as f:
    results = json.load(f)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

colors = {"grid": "#1f77b4", "random": "#ff7f0e", "bayesian": "#2ca02c"}
labels = {
    "grid": "Grid Search",
    "random": "Random Search",
    "bayesian": "Bayesian Optimization (GP-EI)",
}

# (a) Best-so-far vs. trial number -- the CONVENTIONAL view
for key in ["grid", "random", "bayesian"]:
    hist = results[key]
    trials = [h["trial"] for h in hist]
    best = [h["best_so_far"] for h in hist]
    axes[0].plot(trials, best, label=labels[key], color=colors[key], linewidth=2)

axes[0].set_xlabel("Trial number")
axes[0].set_ylabel("Best CV accuracy so far")
axes[0].set_title("(a) Performance vs. number of trials")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

# (b) Best-so-far vs. cumulative wall-clock time -- the PROPOSED cost-aware view
for key in ["grid", "random", "bayesian"]:
    hist = results[key]
    time_ = [h["cumulative_time"] for h in hist]
    best = [h["best_so_far"] for h in hist]
    axes[1].plot(time_, best, label=labels[key], color=colors[key], linewidth=2)

axes[1].set_xlabel("Cumulative tuning time (seconds)")
axes[1].set_ylabel("Best CV accuracy so far")
axes[1].set_title("(b) Performance vs. cumulative tuning cost")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("hpo_comparison.png", dpi=200, bbox_inches="tight")
print("Saved hpo_comparison.png")
