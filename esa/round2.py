"""Explore the five improvements one at a time (seeds 0 to 4). Every run is logged, good or bad."""
import json, sys
import numpy as np
from .experiment import RESULTS
from .improve import DEFAULT, NET, dataset, judged, rule_runs, table

EXPLORE, CONFIRM = range(5), range(5, 15)
LOG = RESULTS / "improvements.jsonl"
MODELS = {"Quantum": dict(model="quantum"), "Neural network": dict(model="mlp"), "Logistic regression": dict(model="lr"),
          "SVM": dict(model="svm"), "XGBoost, 8 features": dict(model="xgb"), "XGBoost, all features": dict(model="xgb", k=None)}
KEYS = ["recall", "precision", "f2", "pr_auc", "tp", "fp", "fn"]


def steps(cfg):
    yield "Before", {}, "one fold"
    yield "0 pooled threshold", {}, "pooled"
    yield "1 change from latest risk", dict(target="change"), "pooled"
    yield "2 trend features", dict(feats="trend"), "pooled"
    yield "3 misses cost 4x", dict(loss="miss4"), "pooled"
    if cfg["model"] in NET:
        yield "3 smooth F2 loss", dict(loss="f2"), "pooled"
    yield "4 calibration, Platt", {}, "platt"
    yield "4 calibration, isotonic", {}, "isotonic"
    yield "5 rule plus model, stacked", {}, "stack"
    yield "5 rule or model alerts", {}, "either"
    yield "5 rule and model agree", {}, "both"
    yield "5 model starts from the rule", dict(start=True), "pooled"


def record(stage, name, step, cfg, how, seeds, t):
    row = dict(stage=stage, model=name, step=step, config={**DEFAULT, **cfg} if cfg else {}, decision=how, seeds=[int(s) for s in seeds],
               **{k: round(float(t[k].mean()), 5) for k in KEYS}, **{k + "_sd": round(float(t[k].std(ddof=1)), 5) for k in KEYS})
    old = [json.loads(l) for l in LOG.open()] if LOG.exists() else []
    same = lambda o: all(o[k] == row[k] for k in ("stage", "model", "step", "config", "decision", "seeds"))
    if not any(same(o) for o in old):
        with LOG.open("a") as f: f.write(json.dumps(row) + "\n")
    print(f"{name:22} {step:30} recall {row['recall']:.3f}±{row['recall_sd']:.3f} precision {row['precision']:.3f}±{row['precision_sd']:.3f} "
          f"F2 {row['f2']:.3f}±{row['f2_sd']:.3f} PR-AUC {row['pr_auc']:.3f}±{row['pr_auc_sd']:.3f}", flush=True)
    return row


def main(names):
    D = dataset()
    for tuned in (False, True):
        t, _ = table(rule_runs(D, EXPLORE, tuned), D)
        record("explore", "Rule", "tuned threshold" if tuned else "alert at -6", {}, "tuned" if tuned else "fixed", EXPLORE, t)
    for n in names or MODELS:
        for step, extra, how in steps(MODELS[n]):
            cfg = {**MODELS[n], **extra}
            record("explore", n, step, cfg, how, EXPLORE, judged(cfg, D, EXPLORE, how)[0])


if __name__ == "__main__":
    main(sys.argv[1:])
