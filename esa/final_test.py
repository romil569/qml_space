"""Open the ESA test set once, for models already frozen by cross-validation on training events.

Refuses to run if results/test_results.json exists.
"""
import json
import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from .data import HIGH_RISK, build_events, read_csv
from .experiment import RESULTS, Prep, SEEDS, load
from .metrics import best_floor, best_threshold, score
from .models import FIT


def frozen():
    """Best configuration of each kind by mean cross-validated PR-AUC."""
    rows = [json.loads(l) for l in open(RESULTS / "experiments.jsonl")]
    top = lambda ok: max((r for r in rows if ok(r)), key=lambda r: r["pr_auc"])
    return {"Latest-risk rule": dict(model="rule"),
            "Before: original circuit": top(lambda r: r["name"] == "original circuit, 2 best features")["config"],
            "After: best quantum": top(lambda r: r["config"]["model"] in ("vqc", "qkernel"))["config"],
            "Best classical, same features": top(lambda r: r["stage"].endswith("-same"))["config"],
            "Best classical, all features": top(lambda r: r["stage"].endswith("-all"))["config"]}


def main():
    path = RESULTS / "test_results.json"
    if path.exists():
        raise SystemExit("The test set has already been opened. See results/test_results.json.")
    models = frozen()
    (RESULTS / "frozen_models.json").write_text(json.dumps(models, indent=1))
    Xtr, rtr = load()
    private = read_csv("test_data_private.csv").set_index("event_id")["true_risk"]
    Xte, rte = build_events(read_csv("test_data.csv"), labels=private)
    assert len(Xte) == 2167
    Xte = Xte.reindex(columns=Xtr.columns)
    Xte[[c for c in Xte if c.startswith("c_type_")]] = Xte[[c for c in Xte if c.startswith("c_type_")]].fillna(0)
    lt, le = Xtr["risk"].to_numpy(), Xte["risk"].to_numpy()
    A, r, B, rt = Xtr.to_numpy(float), rtr.to_numpy(), Xte.to_numpy(float), rte.to_numpy()
    y, yt = (r >= HIGH_RISK).astype(int), rt >= HIGH_RISK
    out, scores = {}, {}
    for name, cfg in models.items():
        runs, ps = [], []
        for seed in SEEDS:
            if cfg["model"] == "rule":
                p, t, floor = le, HIGH_RISK, HIGH_RISK
            else:
                fit, val = next(StratifiedKFold(5, shuffle=True, random_state=seed).split(A, y))
                prep = Prep(cfg.get("k"), cfg.get("select", "auc")).fit(A[fit], y[fit])
                f = FIT[cfg["model"]](cfg, prep.transform(A[fit]), y[fit], prep.transform(A[val]), y[val], seed)
                pv, p = np.asarray(f(prep.transform(A[val])), float), np.asarray(f(prep.transform(B)), float)
                t = best_threshold(y[val], pv)
                floor = best_floor(r[val], pv >= t, lt[val])
            runs.append(score(rt, p, t, le, floor)); ps.append(p)
        scores[name] = np.array(ps)
        out[name] = {k: [float(np.mean([m[k] for m in runs])), float(np.std([m[k] for m in runs], ddof=1))] for k in runs[0]}
        print(name, {k: (round(v[0], 3), round(v[1], 3)) for k, v in out[name].items()}, flush=True)
    # paired bootstrap over test events
    rng, diffs = np.random.default_rng(0), {}
    q = scores["After: best quantum"]
    others = [n for n in scores if n != "After: best quantum"]
    draws = {n: [] for n in others}
    for _ in range(500):
        i = rng.integers(len(yt), size=len(yt))
        ap = lambda s: np.mean([average_precision_score(yt[i], p[i]) for p in s])
        base = ap(q)
        for n in others:
            draws[n].append(base - ap(scores[n][:1] if n == "Latest-risk rule" else scores[n]))
    for n in others:
        diffs[n] = [float(v) for v in np.percentile(draws[n], [50, 2.5, 97.5])]
    path.write_text(json.dumps(dict(events=len(yt), high_risk=int(yt.sum()), models=out,
                                    quantum_minus_other_pr_auc=diffs), indent=1))
    np.savez_compressed(RESULTS / "test_scores.npz", true_risk=rt, latest_risk=le,
                        **{k.replace(" ", "_"): v for k, v in scores.items()})
    print(diffs)


if __name__ == "__main__":
    main()
