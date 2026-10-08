"""
Extended experiment: cost-aware comparison of four hyperparameter optimization
strategies on three classification datasets, repeated over ten seeds.

Methods : grid (truncated, shuffled grid), random search, GP-EI (Matern 2.5),
          TPE (Optuna).
Cost    : cumulative wall-clock seconds = model evaluation time + the time the
          method spends proposing the next configuration.
Usage   : python experiment_extended.py <dataset> [n_seeds]
          dataset in {digits, breast_cancer, synthetic}
"""
import os, sys, time, json, itertools
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from scipy.stats import norm
from sklearn.datasets import load_digits, load_breast_cancer, make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

N_TRIALS = 30
CV_FOLDS = 3
SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]

PARAM_RANGES = {"n_estimators": (10, 200), "max_depth": (2, 30),
                "min_samples_split": (2, 20), "max_features_frac": (0.1, 1.0)}
GRID_VALUES = {"n_estimators": [10, 50, 100, 150, 200],
               "max_depth": [2, 8, 15, 22, 30],
               "min_samples_split": [2, 6, 11, 16, 20],
               "max_features_frac": [0.1, 0.3, 0.55, 0.8, 1.0]}

def load(name):
    if name == "digits":
        return load_digits(return_X_y=True)
    if name == "breast_cancer":
        return load_breast_cancer(return_X_y=True)
    if name == "synthetic":
        return make_classification(n_samples=2000, n_features=20, n_informative=10,
                                   n_redundant=4, n_classes=3, random_state=0)
    raise ValueError(name)

def decode(x):
    r = PARAM_RANGES
    return {
        "n_estimators": max(1, int(round(r["n_estimators"][0] + x[0] * (r["n_estimators"][1] - r["n_estimators"][0])))),
        "max_depth": max(1, int(round(r["max_depth"][0] + x[1] * (r["max_depth"][1] - r["max_depth"][0])))),
        "min_samples_split": max(2, int(round(r["min_samples_split"][0] + x[2] * (r["min_samples_split"][1] - r["min_samples_split"][0])))),
        "max_features": max(0.05, min(1.0, r["max_features_frac"][0] + x[3] * (r["max_features_frac"][1] - r["max_features_frac"][0]))),
    }

def make_model(p, seed):
    return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                  min_samples_split=p["min_samples_split"], max_features=p["max_features"],
                                  random_state=seed, n_jobs=1)

def evaluate(p, Xtr, ytr, seed):
    t0 = time.perf_counter()
    s = cross_val_score(make_model(p, seed), Xtr, ytr, cv=CV_FOLDS, scoring="accuracy").mean()
    return float(s), time.perf_counter() - t0

def expected_improvement(Xc, gp, y_best, xi=0.01):
    mu, sd = gp.predict(Xc, return_std=True)
    sd = np.maximum(sd, 1e-9)
    imp = mu - y_best - xi
    z = imp / sd
    ei = imp * norm.cdf(z) + sd * norm.pdf(z)
    ei[sd < 1e-9] = 0.0
    return ei

# each method is a generator-like object: propose() -> params, tell(params, score)
class Grid:
    name = "grid"
    def __init__(self, seed):
        combos = list(itertools.product(*[GRID_VALUES[k] for k in
                      ("n_estimators", "max_depth", "min_samples_split", "max_features_frac")]))
        rng = np.random.RandomState(seed); rng.shuffle(combos)
        self.combos = combos[:N_TRIALS]; self.i = 0
    def propose(self):
        c = self.combos[self.i]; self.i += 1
        return {"n_estimators": c[0], "max_depth": c[1], "min_samples_split": c[2], "max_features": c[3]}
    def tell(self, p, s): pass

class Rand:
    name = "random"
    def __init__(self, seed): self.rng = np.random.RandomState(seed)
    def propose(self): return decode(self.rng.uniform(0, 1, size=4))
    def tell(self, p, s): pass

class GPEI:
    name = "gp_ei"
    def __init__(self, seed, n_init=5):
        self.rng = np.random.RandomState(seed); self.n_init = n_init
        self.gp = GaussianProcessRegressor(kernel=Matern(nu=2.5), normalize_y=True,
                                           n_restarts_optimizer=2, random_state=seed)
        self.X, self.y, self.last = [], [], None
    def propose(self):
        if len(self.X) < self.n_init:
            x = self.rng.uniform(0, 1, size=4)
        else:
            self.gp.fit(np.array(self.X), np.array(self.y))
            cand = self.rng.uniform(0, 1, size=(200, 4))
            x = cand[np.argmax(expected_improvement(cand, self.gp, max(self.y)))]
        self.last = x
        return decode(x)
    def tell(self, p, s):
        self.X.append(self.last); self.y.append(s)

class TPE:
    name = "tpe"
    def __init__(self, seed):
        self.study = optuna.create_study(direction="maximize",
                      sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=5))
        self.t = None
    def propose(self):
        self.t = self.study.ask()
        return {"n_estimators": self.t.suggest_int("n_estimators", *PARAM_RANGES["n_estimators"]),
                "max_depth": self.t.suggest_int("max_depth", *PARAM_RANGES["max_depth"]),
                "min_samples_split": self.t.suggest_int("min_samples_split", *PARAM_RANGES["min_samples_split"]),
                "max_features": self.t.suggest_float("max_features", *PARAM_RANGES["max_features_frac"])}
    def tell(self, p, s): self.study.tell(self.t, s)

METHODS = [Grid, Rand, GPEI, TPE]

def run_method(cls, seed, Xtr, ytr):
    m = cls(seed); hist = []; best = -np.inf; best_p = None; cum = 0.0
    for i in range(N_TRIALS):
        t0 = time.perf_counter(); p = m.propose(); over = time.perf_counter() - t0
        s, ev = evaluate(p, Xtr, ytr, seed)
        t1 = time.perf_counter(); m.tell(p, s); over += time.perf_counter() - t1
        cum += ev + over
        if s > best: best, best_p = s, p
        hist.append({"trial": i + 1, "score": s, "best_so_far": best, "eval_time": ev,
                     "overhead": over, "cumulative_time": cum, "params": p})
    return hist, best_p

def main():
    name = sys.argv[1]; n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else len(SEEDS)
    X, y = load(name); out = {"dataset": name, "n_samples": int(X.shape[0]), "n_features": int(X.shape[1]),
                              "n_classes": int(len(set(y))), "runs": {}}
    for seed in SEEDS[:n_seeds]:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
        out["runs"][str(seed)] = {}
        for cls in METHODS:
            hist, bp = run_method(cls, seed, Xtr, ytr)
            test = float(make_model(bp, seed).fit(Xtr, ytr).score(Xte, yte))
            out["runs"][str(seed)][cls.name] = {"history": hist, "best_params": bp, "test_acc": test}
            print(name, seed, cls.name, round(hist[-1]["best_so_far"], 4), round(hist[-1]["cumulative_time"], 1), flush=True)
        json.dump(out, open(f"results_{name}.json", "w"))
main()
