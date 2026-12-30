"""The failure loop: compare one change with the current model and apply the rules in results/LOOP_RULES.md."""
import json
import numpy as np
from .confirm import boot, interval
from .experiment import RESULTS
from .improve import DEFAULT, dataset, judged
from .data import HIGH_RISK

SEEDS, LOG = range(20, 25), RESULTS / "loop.jsonl"
START = (dict(model="quantum", start=True), "pooled")


def summary(t, n):
    out = {k: [round(float(t[k].mean()), 4), round(float(t[k].std(ddof=1)), 4)] for k in ("recall", "precision", "f2", "pr_auc", "tp", "fp", "fn")}
    acc = 1 - (t["fp"] + t["fn"]) / n
    return out | {"accuracy": [round(float(acc.mean()), 5), round(float(acc.std(ddof=1)), 5)]}


def groups(D, a):
    """Average misses and false alarms per run, by cause."""
    y, L, r, p = D["r"] >= HIGH_RISK, D["latest"], D["r"], a.mean(0)
    up = L >= HIGH_RISK
    miss = {"looked very safe (below -8)": y & (L < -8), "looked just safe (-8 to -6)": y & (L >= -8) & ~up, "already above the line": y & up}
    false = {"above the line, risk later fell": ~y & up & (r < -7), "above the line, ended just under it": ~y & up & (r >= -7), "never above the line": ~y & ~up}
    return dict(missed={k: [round(float(((1 - p) * m).sum()), 1), int(m.sum())] for k, m in miss.items()},
                false_alarms={k: [round(float((p * m).sum()), 1), int(m.sum())] for k, m in false.items()})


def attempt(rnd, name, cause, new, old, D=None, note=""):
    D = D or dataset(); y = D["r"] >= HIGH_RISK
    (t1, a1), (t0, a0) = judged(new[0], D, SEEDS, new[1]), judged(old[0], D, SEEDS, old[1])
    B = boot(y, dict(new=a1, old=a0)); d = B["new"] - B["old"]
    v = {}
    for i, k in enumerate(("f2", "recall")):
        g = (t1[k] - t0[k]).to_numpy()
        v[k] = dict(gain=round(float(g.mean()), 4), spread=round(float(g.std(ddof=1)), 4), interval=interval(d[:, i]))
        v[k]["real"] = bool(v[k]["interval"][0] > 0 and g.mean() > g.std(ddof=1))
    fa = float(t1["fp"].mean() / t0["fp"].mean() - 1)
    keep = (v["f2"]["real"] or v["recall"]["real"]) and fa <= .10
    row = dict(round=rnd, change=name, target=cause, config={**DEFAULT, **new[0]}, decision=new[1], before=summary(t0, len(y)), after=summary(t1, len(y)),
               gain=v, false_alarm_change=round(fa, 3), kept=keep, failures_after=groups(D, a1), note=note)
    old_rows = [json.loads(l) for l in LOG.open()] if LOG.exists() else []
    if not any(o["round"] == rnd and o["change"] == name for o in old_rows):
        with LOG.open("a") as f: f.write(json.dumps(row) + "\n")
    print(f"ROUND {rnd} {name} -> {'KEPT' if keep else 'rejected'}\n before {row['before']}\n after  {row['after']}\n gain {v} false alarms {fa:+.1%}\n {row['failures_after']}")
    return keep
