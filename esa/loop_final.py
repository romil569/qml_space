"""After the loop: the current model on 10 new seeds, what its quantum part adds, and a learning curve."""
import json
import numpy as np
from .confirm import boot, interval
from .experiment import RESULTS
from .improve import dataset, judged, rule_runs, table
from .loop import SEEDS, START, groups, summary

NEW = range(30, 40)


def main():
    D = dataset(); y = D["r"] >= -6; n = len(y)
    flags, rows, tabs = {}, {}, {}
    def add(k, t, a): flags[k], rows[k], tabs[k] = a, summary(t, n) | {"groups": groups(D, a)}, t; print(k, rows[k], flush=True)
    add("Rule", *table(rule_runs(D, NEW, False), D))
    add("Rule, tuned threshold (hybrid without its quantum part)", *table(rule_runs(D, NEW, True), D))
    for k, c, h in (("Rule + quantum (current model)", *START), ("Quantum alone", dict(model="quantum"), "pooled"),
                    ("Rule + neural network", dict(model="mlp", start=True), "pooled"), ("Rule + logistic regression", dict(model="lr", start=True), "pooled"),
                    ("XGBoost, 8 features", dict(model="xgb"), "platt"), ("XGBoost, all features", dict(model="xgb", k=None), "platt")):
        add(k, *judged(c, D, NEW, h))
    B, h = boot(y, flags), "Rule + quantum (current model)"
    diff = {k: {m: dict(gain=round(rows[h][m][0] - rows[k][m][0], 4), interval=interval(B[h][:, i] - B[k][:, i])) for i, m in enumerate(("f2", "recall", "precision"))} for k in flags if k != h}
    for k in flags: rows[k]["f2_interval"] = interval(B[k][:, 0])
    missed_by_all = y & np.all([a.mean(0) <= .5 for a in flags.values()], 0)
    curve = {}
    for name, c, how in (("Rule + quantum", *START), ("XGBoost, all features", dict(model="xgb", k=None), "platt")):
        for s in (1 / 3, 2 / 3, None):
            t, _ = judged({**c, **({"share": round(s, 3)} if s else {})}, D, SEEDS, how)
            curve[f"{name}, {'all' if s is None else round(s, 2)}"] = summary(t, n); print(name, s, curve[f"{name}, {'all' if s is None else round(s, 2)}"], flush=True)
    out = dict(seeds=list(NEW), events=n, high_risk=int(y.sum()), always_safe_accuracy=round(float((~y).mean()), 5), scores=rows, current_minus=diff,
               missed_by_every_method=dict(count=int(missed_by_all.sum()), latest_risk=np.sort(D["latest"][missed_by_all]).round(2).tolist()), learning_curve=curve)
    json.dump(out, (RESULTS / "loop_final.json").open("w"), indent=1)
    print(json.dumps(diff, indent=0)); print(out["missed_by_every_method"], out["always_safe_accuracy"])


if __name__ == "__main__":
    main()
