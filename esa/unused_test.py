"""Open the unused ESA training events once.

These events have a warning at least 2 days ahead, but their last warning came 1 to 2 days before closest approach,
so the first round left them out: the outcome is less certain. No choice has used them. The final recipes and the
success rule are in results/SUCCESS_RULE.md and were committed first.

python -m esa.unused_test --rehearse   checks this script on a slice of the ordinary training events
python -m esa.unused_test --open       opens the unused events; refuses to run twice
"""
import argparse, json
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from .confirm import OUT as CONFIRMED, boot, f2, interval
from .data import CUTOFF_DAYS, FINAL_WITHIN_DAYS, HIGH_RISK, build_events, read_csv
from .experiment import RESULTS
from .improve import FLOOR, INNER, dataset, decide, fit_member
from .round2 import MODELS

OUT, SEEDS = RESULTS / "unused_test.json", range(10)


def unused(columns, seen_ids):
    c = read_csv("train_data.csv")
    last = c.sort_values("time_to_tca").groupby("event_id").first()
    lab = last.loc[(last["time_to_tca"] > FINAL_WITHIN_DAYS) & (last["time_to_tca"] < CUTOFF_DAYS), "risk"]
    X, r = build_events(c, lab)
    assert not set(X.index) & set(seen_ids), "an event was used before"
    X = X.reindex(columns=columns, fill_value=0.0)
    return dict(base=X.to_numpy(float), r=r.to_numpy(float), latest=X["risk"].to_numpy(float))


def member(cfg, D, N, seed, j):
    y = (D["r"] >= HIGH_RISK).astype(int)
    fit, val = list(StratifiedKFold(INNER, shuffle=True, random_state=seed + 1000).split(y, y))[j]
    prep, f = fit_member(cfg, D, fit, val, seed * 100 + j)
    b = lambda d: np.maximum(d["latest"], FLOOR) - HIGH_RISK
    return seed, j, val, f(prep.transform(D["base"][val]), b(D)[val]), f(prep.transform(N["base"]), b(N))


def evaluate(D, N, final):
    n, m = len(D["r"]), len(N["r"])
    both = {k: np.r_[D[k], N[k]] for k in ("r", "latest")}  # decide() indexes one table: training events, then new ones
    y = N["r"] >= HIGH_RISK
    flags, ap = {"Rule": (N["latest"] >= HIGH_RISK)[None]}, {"Rule": [average_precision_score(y, N["latest"])]}
    for name, base in MODELS.items():
        for tag, cfg, how in (("before", {**final[name]["config"], "target": "class", "feats": "base", "loss": "plain", "start": False}, "one fold"),
                              ("after", final[name]["config"], final[name]["decision"])):
            assert cfg["feats"] == "base"
            got = Parallel(4)(delayed(member)(cfg, D, N, s, j) for s in SEEDS for j in range(INNER))
            A, P = [], []
            for s in SEEDS:
                g = sorted((x for x in got if x[0] == s), key=lambda x: x[1])
                oof, part = np.empty(n), np.empty(n, int)
                for _, j, val, o, _ in g: oof[val], part[val] = o, j
                p, a = decide(dict(seed=s, rest=np.arange(n), held=np.arange(n, n + m), oof=oof, part=part, out=np.array([x[4] for x in g])), both, how)
                A.append(a); P.append(average_precision_score(y, p))
            flags[f"{name}: {tag}"], ap[f"{name}: {tag}"] = np.array(A), P
            print("done", name, tag, flush=True)
    B, res = boot(y, flags, 10000), {}
    for k, a in flags.items():
        tp, fp = (a & y).sum(1), (a & ~y).sum(1); vote = a.mean(0) > .5
        v = dict(recall=tp / y.sum(), precision=tp / np.maximum(1, tp + fp), f2=f2(tp, fp, y.sum()), pr_auc=np.array(ap[k]), caught=tp, missed=y.sum() - tp, false_alarms=fp)
        res[k] = {**{q: [float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else 0.0] for q, x in v.items()},
                  "interval": {q: interval(B[k][:, i]) for i, q in enumerate(["f2", "recall", "precision"])},
                  "majority": dict(caught=int((vote & y).sum()), missed=int((~vote & y).sum()), false_alarms=int((vote & ~y).sum()))}
    q, diff = "Quantum: after", {}
    for k in flags:
        if k != q:
            d = B[q] - B[k]
            diff[k] = {m_: dict(gain=round(res[q][m_][0] - res[k][m_][0], 4), interval=interval(d[:, i])) for i, m_ in enumerate(["f2", "recall", "precision"])}
    x = B["XGBoost, all features: after"] - B["Rule"]
    xr = {q_: dict(gain=round(res["XGBoost, all features: after"][q_][0] - res["Rule"][q_][0], 4), interval=interval(x[:, i])) for i, q_ in enumerate(["f2", "recall", "precision"])}
    return dict(xgboost_after_minus_rule=xr, events=m, high_risk=int(y.sum()), runs=len(SEEDS), scores=res, quantum_after_minus=diff)


def show(R):
    print(R["events"], "events,", R["high_risk"], "high risk")
    for k, v in R["scores"].items():
        print(f"{k:32}", " ".join(f"{m} {v[m][0]:.3f}±{v[m][1]:.3f}" for m in ("recall", "precision", "f2", "pr_auc")), "F2 95%", v["interval"]["f2"], "majority", list(v["majority"].values()))
    for k, v in R["quantum_after_minus"].items(): print("quantum after minus", k, v["f2"])
    print("XGBoost after minus rule", R["xgboost_after_minus_rule"]["f2"])


if __name__ == "__main__":
    a = argparse.ArgumentParser(); g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--rehearse", action="store_true"); g.add_argument("--open", action="store_true")
    a = a.parse_args()
    D, final = dataset(), json.load(CONFIRMED.open())["final"]
    if a.rehearse:
        y = D["r"] >= HIGH_RISK
        t, h = next(StratifiedKFold(5, shuffle=True, random_state=99).split(y, y))
        cut = lambda i: {k: D[k][i] for k in ("base", "r", "latest")}
        show(evaluate(cut(t), cut(h), final))
    else:
        if OUT.exists(): raise SystemExit("The unused events were already opened. See results/unused_test.json")
        from .experiment import load
        X, _ = load()
        R = evaluate(D, unused(list(X.columns), X.index), final)
        json.dump(R, OUT.open("w"), indent=1); show(R)
