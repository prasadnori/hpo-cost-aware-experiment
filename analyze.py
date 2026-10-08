"""Analysis + figures for the extended HPO experiment.
Usage: python3 analyze.py   (reads results_*.json, writes out/ with figures, tables.json)"""
import json, os, glob, itertools
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "out"; os.makedirs(OUT, exist_ok=True)
METHODS = ["grid", "random", "gp_ei", "tpe"]
LABEL = {"grid": "Grid", "random": "Random", "gp_ei": "GP-EI", "tpe": "TPE"}
COL = {"grid": "#7f7f7f", "random": "#1f77b4", "gp_ei": "#d62728", "tpe": "#2ca02c"}
MK = {"grid": "s", "random": "o", "gp_ei": "^", "tpe": "D"}
DS_LABEL = {"digits": "Digits", "breast_cancer": "Breast Cancer", "synthetic": "Synthetic"}
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 10,
                     "legend.fontsize": 8, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "pdf.fonttype": 42, "ps.fonttype": 42})

def load():
    data = {}
    for f in sorted(glob.glob("results_*.json")):
        d = json.load(open(f))
        data[d["dataset"]] = d
    return data

def curves(runs, m, grid_n=200):
    """Per-seed (time, best_so_far) step curves resampled on a common cumulative-cost grid."""
    cs = []
    for s, r in runs.items():
        if m not in r: continue
        h = r[m]["history"]
        t = np.array([x["cumulative_time"] for x in h]); b = np.array([x["best_so_far"] for x in h])
        cs.append((t, b))
    return cs

def at_time(t, b, T):
    i = np.searchsorted(t, T, side="right") - 1
    return np.nan if i < 0 else b[i]

def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2: return (np.nan, np.nan)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), h

def metrics(runs):
    seeds = [s for s in runs if all(m in runs[s] for m in METHODS)]  # complete seeds only
    runs = {s: runs[s] for s in seeds}
    res = {m: {} for m in METHODS}
    for m in METHODS:
        H = [runs[s][m]["history"] for s in seeds]
        res[m]["best_val"] = [h[-1]["best_so_far"] for h in H]
        res[m]["test"] = [runs[s][m]["test_acc"] for s in seeds]
        res[m]["total_cost"] = [h[-1]["cumulative_time"] for h in H]
        res[m]["overhead"] = [sum(x["overhead"] for x in h) for h in H]
        res[m]["eval"] = [sum(x["eval_time"] for x in h) for h in H]
        # curves over trial index
        res[m]["bsf_trial"] = np.array([[x["best_so_far"] for x in h] for h in H])
    # common budgets: fractions of the median total cost of the cheapest method
    T_all = np.median([res[m]["total_cost"] for m in METHODS])
    fr = {}
    for f in (0.25, 0.5, 0.75, 1.0):
        T = f * T_all
        fr[f] = {m: [at_time(*c, T) for c in curves(runs, m)] for m in METHODS}
    res["_budget"] = {"T_all": T_all, "frac": fr}
    # time to 99% of the best score reached by any method in that seed
    ttb = {m: [] for m in METHODS}; auc = {m: [] for m in METHODS}
    for i, s in enumerate(seeds):
        best = max(res[m]["best_val"][i] for m in METHODS)
        Tmax = max(res[m]["total_cost"][i] for m in METHODS)
        for m in METHODS:
            h = runs[s][m]["history"]
            t = np.array([x["cumulative_time"] for x in h]); b = np.array([x["best_so_far"] for x in h])
            hit = np.where(b >= 0.99 * best)[0]
            ttb[m].append(t[hit[0]] if len(hit) else np.nan)
            # area under best-so-far vs cost on [0, Tmax], normalised (PpCC area)
            tt = np.concatenate([[0], t, [Tmax]]); bb = np.concatenate([[0], b, [b[-1]]])
            auc[m].append(np.sum(bb[:-1] * np.diff(tt)) / Tmax / best)
    res["_ttb"] = ttb; res["_auc"] = auc; res["_seeds"] = seeds
    return res

def wilcoxon(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a, b): return 1.0
    try: return stats.wilcoxon(a, b).pvalue
    except Exception: return np.nan

def rank_reversals(res, fracs=(0.25, 0.5, 0.75, 1.0)):
    """Ranking of methods by mean best-so-far at each budget fraction; list of rankings."""
    rk = {}
    for f in fracs:
        means = {m: np.nanmean(res["_budget"]["frac"][f][m]) for m in METHODS}
        rk[f] = sorted(METHODS, key=lambda m: -means[m])
    return rk

def main():
    data = load(); allres = {}; tables = {}
    for ds, d in data.items():
        res = metrics(d["runs"]); allres[ds] = res
        t = {"n_seeds": len(res["_seeds"]), "methods": {}}
        for m in METHODS:
            row = {}
            for k in ("best_val", "test", "total_cost", "overhead"):
                mu, h = ci(res[m][k]); row[k] = [mu, h]
            for k, src in (("t99", res["_ttb"]), ("auc", res["_auc"])):
                mu, h = ci(src[m]); row[k] = [mu, h]
            for f in (0.25, 0.5, 0.75, 1.0):
                mu, h = ci(res["_budget"]["frac"][f][m]); row[f"b{int(f*100)}"] = [mu, h]
            t["methods"][m] = row
        t["T_all"] = res["_budget"]["T_all"]
        t["ranking"] = {str(f): r for f, r in rank_reversals(res).items()}
        t["wilcoxon_test"] = {f"{a}-{b}": wilcoxon(res[a]["test"], res[b]["test"])
                              for a, b in itertools.combinations(METHODS, 2)}
        t["wilcoxon_val"] = {f"{a}-{b}": wilcoxon(res[a]["best_val"], res[b]["best_val"])
                             for a, b in itertools.combinations(METHODS, 2)}
        t["wilcoxon_auc"] = {f"{a}-{b}": wilcoxon(res["_auc"][a], res["_auc"][b])
                             for a, b in itertools.combinations(METHODS, 2)}
        t["overfit_gap"] = {m: ci(np.array(res[m]["best_val"]) - np.array(res[m]["test"])) for m in METHODS}
        tables[ds] = t
    json.dump(tables, open(f"{OUT}/tables.json", "w"), indent=1, default=float)

    dss = [d for d in ("digits", "breast_cancer", "synthetic") if d in data]
    # Figure A: PpCC (best validation score vs cumulative cost), mean +/- 95% CI band, one panel per dataset
    fig, ax = plt.subplots(1, len(dss), figsize=(7.0, 2.75), squeeze=False)
    for j, ds in enumerate(dss):
        a = ax[0, j]; runs = data[ds]["runs"]
        res = allres[ds]; Tmax = max(np.max(res[m]["total_cost"]) for m in METHODS)
        grid = np.linspace(0, Tmax, 300)
        for m in METHODS:
            Y = np.array([[at_time(t, b, T) for T in grid] for t, b in curves({s: runs[s] for s in res["_seeds"]}, m)])
            mu = np.nanmean(Y, 0); n = np.sum(~np.isnan(Y), 0)
            se = np.nanstd(Y, 0, ddof=1) / np.sqrt(np.maximum(n, 1)); h = stats.t.ppf(0.975, max(len(Y)-1,1)) * se
            ok = n == len(Y)
            a.plot(grid[ok], mu[ok], color=COL[m], lw=1.5, label=LABEL[m])
            a.fill_between(grid[ok], (mu - h)[ok], np.minimum(mu + h, 1.0)[ok], color=COL[m], alpha=0.15)
        a.set_xlabel("Cumulative cost (s)"); a.set_title(DS_LABEL.get(ds, ds))
        if j == 0: a.set_ylabel("Best CV accuracy")
        a.grid(alpha=0.3)
        lo = np.nanmin([np.nanmean([x[1][0] for x in curves(runs, m)]) for m in METHODS])
        a.set_ylim(bottom=np.nanmin([np.nanmean(allres[ds][m]["bsf_trial"][:, 4]) for m in METHODS]) - 0.015)
    ax[0, 0].legend(loc="lower right")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_ppcc.png", dpi=600); fig.savefig(f"{OUT}/fig_ppcc.pdf"); plt.close(fig)

    # Figure B: best-so-far vs trial number
    fig, ax = plt.subplots(1, len(dss), figsize=(7.0, 2.75), squeeze=False)
    for j, ds in enumerate(dss):
        a = ax[0, j]
        for m in METHODS:
            B = allres[ds][m]["bsf_trial"]; mu = B.mean(0); h = stats.t.ppf(0.975, max(len(B)-1,1)) * B.std(0, ddof=1) / np.sqrt(len(B))
            x = np.arange(1, B.shape[1] + 1)
            a.plot(x, mu, color=COL[m], lw=1.5, label=LABEL[m]); a.fill_between(x, mu - h, mu + h, color=COL[m], alpha=0.15)
        a.set_xlabel("Trial number"); a.set_title(DS_LABEL.get(ds, ds)); a.grid(alpha=0.3)
        if j == 0: a.set_ylabel("Best CV accuracy")
        a.set_ylim(bottom=np.min([allres[ds][m]["bsf_trial"][:, 2].mean() for m in METHODS]) - 0.01)
    ax[0, 0].legend(loc="lower right")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_trials.png", dpi=600); fig.savefig(f"{OUT}/fig_trials.pdf"); plt.close(fig)

    # Figure C: score at budget fractions (grouped bars, CI whiskers)
    fig, ax = plt.subplots(1, len(dss), figsize=(7.0, 2.75), squeeze=False)
    fr = (0.25, 0.5, 0.75, 1.0); w = 0.2
    for j, ds in enumerate(dss):
        a = ax[0, j]
        for k, m in enumerate(METHODS):
            mus, hs = zip(*[ci(allres[ds]["_budget"]["frac"][f][m]) for f in fr])
            a.bar(np.arange(4) + (k - 1.5) * w, mus, w, yerr=hs, color=COL[m], label=LABEL[m], capsize=2)
        a.set_xticks(range(4)); a.set_xticklabels([f"{int(f*100)}%" for f in fr])
        a.set_xlabel("Share of cost budget"); a.set_title(DS_LABEL.get(ds, ds)); a.grid(alpha=0.3, axis="y")
        lo = np.nanmin([ci(allres[ds]["_budget"]["frac"][0.25][m])[0] - ci(allres[ds]["_budget"]["frac"][0.25][m])[1] for m in METHODS])
        hi = np.nanmax([ci(allres[ds]["_budget"]["frac"][1.0][m])[0] + ci(allres[ds]["_budget"]["frac"][1.0][m])[1] for m in METHODS])
        a.set_ylim(lo - 0.006, hi + 0.012)
        if j == 0: a.set_ylabel("Best CV accuracy")
    ax[0, 0].legend(loc="upper left", ncol=2, fontsize=7.5)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_budget.png", dpi=600); fig.savefig(f"{OUT}/fig_budget.pdf"); plt.close(fig)

    # Figure D: overhead share of cost
    fig, ax = plt.subplots(figsize=(3.3, 2.7))
    for k, ds in enumerate(dss):
        for i, m in enumerate(METHODS):
            sh = 100 * np.array(allres[ds][m]["overhead"]) / np.array(allres[ds][m]["total_cost"])
            mu, h = ci(sh)
            ax.bar(k + (i - 1.5) * 0.2, mu, 0.2, yerr=h, color=COL[m], capsize=2, label=LABEL[m] if k == 0 else None)
    ax.set_xticks(range(len(dss))); ax.set_xticklabels([DS_LABEL.get(d, d) for d in dss])
    ax.set_ylabel("Overhead (% of total cost)"); ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_overhead.png", dpi=600); fig.savefig(f"{OUT}/fig_overhead.pdf"); plt.close(fig)

    # Figure E: validation vs test (overfit gap)
    fig, ax = plt.subplots(figsize=(3.3, 2.7))
    for k, ds in enumerate(dss):
        for i, m in enumerate(METHODS):
            g = np.array(allres[ds][m]["best_val"]) - np.array(allres[ds][m]["test"])
            mu, h = ci(g * 100)
            ax.bar(k + (i - 1.5) * 0.2, mu, 0.2, yerr=h, color=COL[m], capsize=2, label=LABEL[m] if k == 0 else None)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(dss))); ax.set_xticklabels([DS_LABEL.get(d, d) for d in dss])
    ax.set_ylabel("CV minus test accuracy (points)"); ax.set_ylim(-5.2, 2.0)
    ax.legend(loc="lower center", ncol=2, fontsize=7.5); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_overfit.png", dpi=600); fig.savefig(f"{OUT}/fig_overfit.pdf"); plt.close(fig)
    print("done", {ds: tables[ds]["n_seeds"] for ds in tables})

if __name__ == "__main__":
    main()
