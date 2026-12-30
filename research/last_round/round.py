"""Run the last round exactly as RULES.md says: stage A, stage B, then the final on seeds 40 to 49."""
import json
import numpy as np
from esa.confirm import interval
from esa.data import HIGH_RISK
from esa.improve import decide, rule_runs, table
from ..arch import HERE, data
from ..verdict import pairs
from .models import run

OUT, SCREEN, FINAL = HERE / "last_round" / "results", range(20, 23), range(40, 50); OUT.mkdir(exist_ok=True)
LOG = OUT / "screening.jsonl"


def result(cfg, D, seeds):
    how = "platt" if cfg["design"] == "xgb" else "pooled"
    return table([(x["seed"], x["held"], *decide(x, D, how)) for x in run(cfg, D, seeds)], D)


def brief(t, n):
    acc = 1 - (t["fp"] + t["fn"]) / n
    return {m: [float(t[m].mean()), float(t[m].std(ddof=1))] for m in ("f2", "recall", "precision", "pr_auc", "tp", "fp", "fn")} | dict(accuracy=[float(acc.mean()), float(acc.std(ddof=1))])


def main():
    D = data(); n = len(D["r"]); y = D["r"] >= HIGH_RISK; rows = []; LOG.unlink(missing_ok=True)

    def screen(stage, name, family, cfg):
        r = dict(stage=stage, name=name, family=family, config=cfg, **brief(result(cfg, D, SCREEN)[0], n)); rows.append(r)
        with LOG.open("a") as f: f.write(json.dumps(r) + "\n")
        print(stage, f"{name} [{family}]", {k: [round(v, 3) for v in r[k]] for k in ("f2", "recall", "precision", "pr_auc", "fp")}, flush=True); return r

    A = {"A0 original data": {}, "A1 more cutoffs": dict(extra=1), "A2 + removed events": dict(extra=2), "A3 yes/no and risk value": dict(extra=2, learn="both"),
         "A4 risk value only": dict(extra=2, learn="value"), "A5 pre-trained, original data": dict(pre=1), "A6 pre-trained, A2 data": dict(extra=2, pre=1)}
    for name, c in A.items():
        for k in ("quantum", "twin"): screen("A", name, k, dict(design="head", kind=k, **c))
        if name[:2] in ("A0", "A1", "A2", "A4"): screen("A", name, "xgb", dict(design="xgb", **c))
    top = lambda fam, st="AB": max((r for r in rows if r["family"] == fam and r["stage"] in st), key=lambda r: r["f2"][0])
    data_of = top("quantum")["config"].get("extra", 0); print("stage B data: extra =", data_of, flush=True)
    for name, c in {"B1 corrects XGBoost": dict(design="head", xgb="correct"), "B2 boosted 16 circuits": dict(design="boost"), "B3 distilled from XGBoost": dict(design="head", xgb="distill"),
                    "B4 fixed random circuits": dict(design="reservoir"), "B5 QBoost team": dict(design="qboost")}.items():
        for k in ("quantum", "twin"): screen("B", name, k, dict(c, kind=k, extra=data_of))
    q = sorted((r for r in rows if r["family"] == "quantum" and r["name"] != "A0 original data"), key=lambda r: -r["f2"][0])[:2]
    x0 = next(r for r in rows if r["name"] == "A0 original data" and r["family"] == "xgb"); x1 = max((r for r in rows if r["family"] == "xgb" and r is not x0), key=lambda r: r["f2"][0])
    best_xgb = "XGBoost, original data" if x0["f2"][0] >= x1["f2"][0] else "XGBoost, extra data"
    print("FINALISTS", [r["name"] for r in q], "| extra-data XGBoost:", x1["name"], "| best XGBoost:", best_xgb, flush=True)
    got = {"Latest-risk rule": table(rule_runs(D, FINAL, False), D), "Rule, tuned threshold": table(rule_runs(D, FINAL, True), D), "XGBoost, original data": result(x0["config"], D, FINAL), "XGBoost, extra data": result(x1["config"], D, FINAL)}
    for r in q:
        for k in ("quantum", "twin"): got[f"{r['name']} [{k}]"] = result(dict(r["config"], kind=k), D, FINAL); print("done", r["name"], k, flush=True)
    B = pairs(y, {k: a for k, (_, a) in got.items()}); final = {k: brief(t, n) | dict(f2_interval=interval(B[k][:, 0])) for k, (t, _) in got.items()}; versus = {}
    for r in q:
        me = f"{r['name']} [quantum]"; versus[me] = {}
        for k in [k for k in got if k != me and not (k.endswith("]") and r["name"] not in k)]:
            d = B[me] - B[k]; versus[me][k] = {m: [final[me][s][0] - final[k][s][0], *interval(d[:, i])] for i, (m, s) in enumerate((("f2", "f2"), ("recall", "recall"), ("false_alarms", "fp")))}
            lo, hi = versus[me][k]["f2"][1:]; versus[me][k]["verdict"] = "better" if lo > 0 else "worse" if hi < 0 else "tie"
    gap = B["XGBoost, extra data"][:, 0] - B["XGBoost, original data"][:, 0]
    json.dump(dict(variants_screened=len(rows), quantum_variants=sum(r["family"] == "quantum" and r["name"][:2] != "A0" for r in rows), stage_b_extra=data_of, finalists=[r["name"] for r in q], xgb_extra=x1["name"], best_xgb=best_xgb, final=final, versus=versus,
                   xgb_extra_minus_original=[final["XGBoost, extra data"]["f2"][0] - final["XGBoost, original data"]["f2"][0], *interval(gap)]), (OUT / "final.json").open("w"), indent=1)
    for k, v in final.items(): print("FINAL", k, {m: [round(x, 3) for x in v[m]] for m in ("f2", "recall", "precision", "pr_auc", "tp", "fp", "accuracy", "f2_interval")})
    print(json.dumps(versus, indent=1))


if __name__ == "__main__":
    main()
