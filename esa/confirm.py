"""Pick each model's final recipe on seeds 0 to 4, then check it on ten seeds that no choice has seen.

Selection rule, written before the exploration finished:
1. For each model, a change "helps" if its mean F2 beats the same model with only the pooled threshold.
2. The candidates are every single step, plus one recipe that joins the helpful training changes with the best decision step.
3. The candidate with the highest mean F2 on seeds 0 to 4 is final. Ties go to the simpler one.
"""
import json
import numpy as np
from .experiment import RESULTS
from .improve import DEFAULT, dataset, judged, rule_runs, table
from .round2 import CONFIRM, EXPLORE, LOG, MODELS, record

OUT = RESULTS / "confirmation.json"


def f2(tp, fp, pos):
    return 5 * tp / np.maximum(1e-9, tp + fp + 4 * pos)


def boot(y, flags, n=4000, seed=0):
    """Resample events; each resample gives every method its mean over seeds. flags: name -> (seeds, events)."""
    rng, out = np.random.default_rng(seed), {k: [] for k in flags}
    for _ in range(n // 200):
        W = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), size=200).astype(np.float32)
        pos = W @ y.astype(np.float32)
        for k, a in flags.items():
            tp, al = W @ (a & y).T.astype(np.float32), W @ a.T.astype(np.float32)
            out[k].append(np.stack([f2(tp, al - tp, pos[:, None]).mean(1), (tp / pos[:, None]).mean(1), (tp / np.maximum(1, al)).mean(1)], 1))
    return {k: np.concatenate(v) for k, v in out.items()}


def interval(v):
    return [round(float(x), 4) for x in np.quantile(v, [.025, .975])]


def choose(D):
    rows = [json.loads(l) for l in LOG.open()]
    final = {}
    for n, base in MODELS.items():
        R = {r["step"]: r for r in rows if r["stage"] == "explore" and r["model"] == n}
        ref = R["0 pooled threshold"]["f2"]
        extra, best_loss = {}, ref
        for s, r in R.items():
            if r["decision"] != "pooled" or r["f2"] <= ref: continue
            if s[0] == "1": extra["target"] = "change"
            if s[0] == "2": extra["feats"] = "trend"
            if s[0] == "3" and r["f2"] > best_loss: extra["loss"], best_loss = r["config"]["loss"], r["f2"]
            if s == "5 model starts from the rule": extra["start"] = True
        if extra.get("target") == "change": extra.pop("loss", None)  # the change target has its own loss
        how = max((r for s, r in R.items() if s != "Before" and r["config"] == R["0 pooled threshold"]["config"]), key=lambda r: r["f2"])["decision"]
        cfg = {**base, **extra}
        record("explore", n, "helpful changes joined", cfg, how, EXPLORE, judged(cfg, D, EXPLORE, how)[0])
        rows2 = [json.loads(l) for l in LOG.open()]
        c = max((r for r in rows2 if r["stage"] == "explore" and r["model"] == n and r["step"] != "Before"), key=lambda r: r["f2"])
        final[n] = dict(step=c["step"], config=c["config"], decision=c["decision"], explore_f2=c["f2"])
        print("FINAL", n, final[n], flush=True)
    return final


def main():
    D = dataset(); y = D["r"] >= -6
    final = choose(D)
    flags, res = {}, {}
    def add(name, stage, cfg, how, t, a):
        record("confirm", stage[0], stage[1], cfg, how, CONFIRM, t); flags[name] = a
        res[name] = {k: [float(t[k].mean()), float(t[k].std(ddof=1))] for k in t}
    t, a = table(rule_runs(D, CONFIRM, False), D); add("Rule", ("Rule", "alert at -6"), {}, "fixed", t, a)
    for n, base in MODELS.items():
        add(f"{n}: before", (n, "Before"), base, "one fold", *judged(base, D, CONFIRM, "one fold"))
        add(f"{n}: after", (n, final[n]["step"]), final[n]["config"], final[n]["decision"], *judged(final[n]["config"], D, CONFIRM, final[n]["decision"]))
    B = boot(y, flags)
    for k in flags: res[k]["interval"] = {m: interval(B[k][:, i]) for i, m in enumerate(["f2", "recall", "precision"])}
    q = "Quantum: after"
    diff = {}
    for k in flags:
        if k != q:
            d = B[q] - B[k]
            diff[k] = {m: dict(gain=round(res[q][m][0] - res[k][m][0], 4), interval=interval(d[:, i])) for i, m in enumerate(["f2", "recall", "precision"])}
    x = B["XGBoost, all features: after"] - B["Rule"]
    xr = {m: dict(gain=round(res["XGBoost, all features: after"][m][0] - res["Rule"][m][0], 4), interval=interval(x[:, i])) for i, m in enumerate(["f2", "recall", "precision"])}
    json.dump(dict(xgboost_after_minus_rule=xr, seeds=list(CONFIRM), final=final, scores=res, quantum_after_minus=diff, events=len(y), high_risk=int(y.sum())), OUT.open("w"), indent=1)
    for k, v in res.items(): print(f"{k:32}", {m: f"{v[m][0]:.3f}±{v[m][1]:.3f}" for m in ("recall", "precision", "f2", "pr_auc", "tp", "fp", "fn")}, v["interval"]["f2"])
    print(json.dumps(xr))


if __name__ == "__main__":
    main()
