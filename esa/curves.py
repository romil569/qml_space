"""Train and validation curves of the best quantum model, averaged over 5 seeds."""
import json
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from .data import HIGH_RISK
from .experiment import RESULTS, Prep, SEEDS, arrays
from .final_test import frozen
from .models import fit_vqc


def one(cfg, X, y, seed):
    fit, val = next(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
    p, h = Prep(cfg["k"], cfg["select"]).fit(X[fit], y[fit]), []
    fit_vqc({**cfg, "patience": 10**9}, p.transform(X[fit]), y[fit], p.transform(X[val]), y[val], seed, h)
    return h


if __name__ == "__main__":
    X, r, _ = arrays(); y = (r >= HIGH_RISK).astype(int)
    hs = Parallel(4)(delayed(one)(frozen()["After: best quantum"], X, y, s) for s in SEEDS)
    out = [{k: float(np.mean([h[i][k] for h in hs])) for k in hs[0][0]} for i in range(len(hs[0]))]
    json.dump(out, open(RESULTS / "quantum_curves.json", "w"), indent=1)
    for o in out[::5] + out[-1:]: print({k: round(v, 3) for k, v in o.items()})
