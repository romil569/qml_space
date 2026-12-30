"""Tune each module on seeds 20 to 22, test it on seeds 30 to 39, keep it only if the rules in PROTOCOL.md say so."""
import json, sys
import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score
from esa.confirm import boot, interval
from esa.improve import decide, judged, rule_runs, table
from .arch import RESULTS, V0, V1, Model, data, run

TUNE, TEST = range(20, 23), range(30, 40)
LOG = RESULTS / "tuning.jsonl"


def alerts(runs, D): return table([(x["seed"], x["held"], *decide(x, D, "pooled")) for x in runs], D)


def tune(name, grid, D):
    rows = []
    for c in grid:
        t, _ = alerts(run(c, D, TUNE), D)
        rows.append(dict(step=name, config=c, f2=float(t["f2"].mean()), std=float(t["f2"].std(ddof=1)), recall=float(t["recall"].mean()), pr_auc=float(t["pr_auc"].mean())))
        print(name, c, {k: round(v, 4) for k, v in rows[-1].items() if k not in ("step", "config")}, flush=True)
    with LOG.open("a") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    return max(rows, key=lambda r: r["f2"])["config"]


def summary(t): return {k: [float(t[k].mean()), float(t[k].std(ddof=1))] for k in ("recall", "precision", "f2", "pr_auc", "tp", "fp", "fn")}


def sureness(runs, D):
    """Does the uncertainty find wrong decisions better than the distance from the threshold? Per seed, all events."""
    from esa.metrics import best_threshold
    y, out = D["r"] >= -6, {}
    for s in sorted({x["seed"] for x in runs}):
        near, unsure, wrong = (np.zeros(len(y)) for _ in range(3))
        for x in (x for x in runs if x["seed"] == s):
            t = best_threshold(y[x["rest"]].astype(int), x["oof"]); m = x["out"].mean(0); h = x["held"]
            sd = np.sqrt(x["var"].mean(0) + x["out"].var(0)) + 1e-9
            near[h], unsure[h], wrong[h] = -np.abs(m - t), -np.abs(m - t) / sd, (m >= t) != y[h]
        out[s] = (near, unsure, wrong)
    return out


def sure_test(runs, D, n=1000):
    P, rng = sureness(runs, D), np.random.default_rng(0)
    auc = lambda i: np.array([[roc_auc_score(w[i], a[i]) for a in (n_, u)] for n_, u, w in P.values()]).mean(0)
    N = len(D["r"]); full = auc(np.arange(N)); b = np.array([auc(rng.integers(0, N, N)) for _ in range(n)])
    return dict(auroc_distance=float(full[0]), auroc_uncertainty=float(full[1]), gain=float(full[1] - full[0]), interval=interval(b[:, 1] - b[:, 0]))


def main():
    D = data(); y = D["r"] >= -6
    LOG.unlink(missing_ok=True)
    flags, rows, cfgs = {}, {}, {}

    def add(k, t, a, c=None):
        flags[k], rows[k] = a, summary(t)
        if c: cfgs[k] = c; rows[k]["values"] = Model(c).size()
        print("TEST", k, {m: f"{v[0]:.3f}±{v[1]:.3f}" for m, v in rows[k].items() if m != "values"}, flush=True)

    def gain(new, old):
        B = boot(y, {"n": flags[new], "o": flags[old]}); d = B["n"] - B["o"]
        return {m: dict(gain=rows[new][m][0] - rows[old][m][0], interval=interval(d[:, i])) for i, m in enumerate(("f2", "recall", "precision"))}

    def test(k, c): add(k, *alerts(run(c, D, TEST), D), c)

    add("Rule", *table(rule_runs(D, TEST, False), D)); add("Rule, tuned threshold", *table(rule_runs(D, TEST, True), D))
    add("XGBoost, 8 features", *judged(dict(model="xgb"), D, TEST, "platt")); add("XGBoost, all features", *judged(dict(model="xgb", k=None), D, TEST, "platt"))
    test("V0", V0); test("V1", V1)
    T = tune("V0 twin", [dict(kind="twin", lr=l, decay=d) for l in (.005, .02) for d in (0.0, .001)], D); test("V0 twin", T)
    T = tune("V1 twin", [dict(kind="twin", residual=True, lr=l, decay=d) for l in (.005, .02) for d in (0.0, .001)], D); test("V1 twin", T)
    steps = {"V1": dict(on="V0", **gain("V1", "V0"))}; steps["V1"]["kept"] = steps["V1"]["f2"]["interval"][0] > 0
    kept = "V1" if steps["V1"]["kept"] else "V0"; base, tbase, best = cfgs[kept], cfgs[kept + " twin"], {}
    for v, key, options in (("V2", "memory", (5, 10)), ("V3", "upload", (24, 40)), ("V4", "sure", (-4, -1))):
        c = tune(v, [dict(base, **{key: o}, lr=l) for o in options for l in (.02, .05)], D)
        tc = tune(v + " twin", [dict(tbase, **{key: o}, lr=l) for o in options for l in (.005, .02)], D)
        test(v, c); test(v + " twin", tc); best[key] = c[key]; best["lr"] = c["lr"]
        g = dict(on=kept, **gain(v, kept))
        if v == "V4":
            g["uncertainty"] = sure_test(run(c, D, TEST), D)
            ok = g["f2"]["interval"][1] >= 0 and g["uncertainty"]["interval"][0] > 0
        else: ok = g["f2"]["interval"][0] > 0
        steps[v] = g | dict(kept=bool(ok)); print("STEP", v, steps[v], flush=True)
        if ok: kept, base, tbase = v, c, tc
    full = dict(V1, **best); test("Full stack V1+V2+V3+V4", full)
    test("Full stack twin", dict(tbase if False else cfgs["V1 twin"], memory=best["memory"], upload=best["upload"], sure=best["sure"]))
    B = boot(y, flags)
    for k in flags: rows[k]["f2_interval"], rows[k]["recall_interval"] = interval(B[k][:, 0]), interval(B[k][:, 1])
    versus = {v: {k: gain(v, k)["f2"] for k in ("Rule", "Rule, tuned threshold", "XGBoost, 8 features", "XGBoost, all features", (v + " twin" if v in ("V0", "V1", "V2", "V3", "V4") else "Full stack twin"))} for v in ("V0", "V1", "V2", "V3", "V4", "Full stack V1+V2+V3+V4")}
    for v in versus.values():
        for g in v.values(): g["verdict"] = "wins" if g["interval"][0] > 0 else "loses" if g["interval"][1] < 0 else "ties"
    json.dump(dict(tune_seeds=list(TUNE), test_seeds=list(TEST), events=len(y), high_risk=int(y.sum()), final=kept, steps=steps, scores=rows, configs=cfgs, versus=versus),
              (RESULTS / "ablation.json").open("w"), indent=1)
    print("FINAL", kept)


if __name__ == "__main__":
    main()
