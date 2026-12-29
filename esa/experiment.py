"""Cross-validated experiments on the ESA training events. The test set is never read here."""
import argparse, json, os, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import rankdata, skew
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from .data import HIGH_RISK, build_events, read_csv
from .metrics import best_floor, best_threshold, score
from .models import FIT

RESULTS = Path(__file__).resolve().parent.parent / "results"
SEEDS = range(5)
FOLDS = 5
CACHE = Path(__file__).resolve().parent.parent / "data" / "esa" / "train_events.pkl"


def load():
    import pandas as pd
    if CACHE.exists():
        return pd.read_pickle(CACHE)
    out = build_events(read_csv("train_data.csv"))
    pd.to_pickle(out, CACHE)
    return out


class Prep:
    """Impute, tame heavy tails, standardize and pick features. Fitted on training folds only."""

    def __init__(self, k=None, select="auc", scale="standard"):
        self.k, self.select, self.scale = k, select, scale

    def _base(self, X):
        X = np.where(np.isnan(X), self.med, X)
        return np.where(self.log, np.sign(X) * np.log1p(np.abs(X)), X)

    def fit(self, X, y):
        self.med = np.nan_to_num(np.nanmedian(X, 0))
        self.log = np.zeros(X.shape[1], bool)
        self.log = np.abs(np.nan_to_num(skew(self._base(X)))) > 3
        B = self._base(X)
        self.mu, self.sd = B.mean(0), B.std(0) + 1e-12
        self.pca, self.idx = None, np.arange(X.shape[1])
        Z = self._std(B)
        if self.k and self.select == "pca":
            self.pca = PCA(self.k, random_state=0).fit(Z)
            self.psd = self.pca.transform(Z).std(0)
        elif self.k:
            pos, n1 = y == 1, y.sum()
            auc = (rankdata(Z, axis=0)[pos].sum(0) - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
            C, chosen = np.abs(np.nan_to_num(np.corrcoef(Z.T))), []
            for j in np.argsort(-np.abs(auc - .5)):
                if all(C[j, i] < .9 for i in chosen):
                    chosen.append(j)
                if len(chosen) == self.k:
                    break
            self.idx = np.array(chosen)
        return self

    def _std(self, B):
        return np.clip((B - self.mu) / self.sd, -5, 5)

    def transform(self, X):
        Z = self._std(self._base(X))
        if self.pca is not None:
            return np.clip(self.pca.transform(Z) / self.psd, -5, 5)
        return Z[:, self.idx]


def one_fold(cfg, X, r, latest, seed, fold):
    y = (r >= HIGH_RISK).astype(int)
    parts = [te for _, te in StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(X, y)]
    held, val = parts[fold], parts[(fold + 1) % FOLDS]
    fit = np.concatenate([parts[i] for i in range(FOLDS) if i not in (fold, (fold + 1) % FOLDS)])
    if cfg["model"] == "rule":
        p = {k: latest[i] for k, i in (("val", val), ("held", held))}
        t, floor = HIGH_RISK, HIGH_RISK
    else:
        prep = Prep(cfg.get("k"), cfg.get("select", "auc")).fit(X[fit], y[fit])
        f = FIT[cfg["model"]](cfg, prep.transform(X[fit]), y[fit], prep.transform(X[val]), y[val], seed)
        p = {k: np.asarray(f(prep.transform(X[i])), float) for k, i in (("val", val), ("held", held))}
        t = best_threshold(y[val], p["val"])
        floor = best_floor(r[val], p["val"] >= t, latest[val])
    return dict(seed=seed, fold=fold, held=held, p=p["held"], flag=p["held"] >= t, floor=floor)


def evaluate(cfg, data, seeds=SEEDS, jobs=4):
    """Mean and standard deviation over seeds. Decisions are pooled across the 5 held-out folds."""
    from sklearn.metrics import average_precision_score
    from .metrics import to_risk, challenge_score
    X, r, latest = data
    t0 = time.time()
    out = Parallel(jobs)(delayed(one_fold)(cfg, X, r, latest, s, f) for s in seeds for f in range(FOLDS))
    rows = []
    for s in seeds:
        o = [x for x in out if x["seed"] == s]
        i = np.concatenate([x["held"] for x in o])
        flag = np.concatenate([x["flag"] for x in o])
        m = score(r[i], flag.astype(float), .5, latest[i], HIGH_RISK)
        m["challenge"] = challenge_score(r[i], np.concatenate(
            [to_risk(x["flag"], latest[x["held"]], x["floor"]) for x in o]))
        m["pr_auc"] = np.mean([average_precision_score(r[x["held"]] >= HIGH_RISK, x["p"]) for x in o])
        rows.append(m)
    keys = ["pr_auc", "recall", "precision", "f1", "f2", "challenge", "accuracy"]
    return {**{k: float(np.mean([m[k] for m in rows])) for k in keys},
            **{k + "_sd": float(np.std([m[k] for m in rows], ddof=1)) for k in keys},
            "seconds": round(time.time() - t0, 1)}


def cached(cfg, data):
    """Reuse a logged result for an identical configuration, so an interrupted sweep can resume."""
    f, key = RESULTS / "experiments.jsonl", json.dumps(cfg, sort_keys=True)
    for line in f.open() if f.exists() else ():
        d = json.loads(line)
        if json.dumps(d["config"], sort_keys=True) == key:
            return {k: v for k, v in d.items() if k not in ("stage", "name", "config")}
    return evaluate(cfg, data)


def log(stage, name, cfg, res):
    RESULTS.mkdir(exist_ok=True)
    f = RESULTS / "experiments.jsonl"
    if f.exists() and any(json.loads(l)["config"] == json.loads(json.dumps(cfg)) for l in f.open()):
        return
    with open(RESULTS / "experiments.jsonl", "a") as f:
        f.write(json.dumps(dict(stage=stage, name=name, config=cfg, **res)) + "\n")
    print(f"{stage:9} {name:34} PR-AUC {res['pr_auc']:.3f}±{res['pr_auc_sd']:.3f}  R {res['recall']:.2f} "
          f"P {res['precision']:.2f}  F2 {res['f2']:.3f}±{res['f2_sd']:.3f}  chal {res['challenge']:.2f}  "
          f"acc {res['accuracy']:.3f}  {res['seconds']}s", flush=True)


def arrays():
    X, r = load()
    return X.to_numpy(float), r.to_numpy(float), X["risk"].to_numpy(float)
