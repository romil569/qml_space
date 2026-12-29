"""QML Space backend. Serves the trained models' real outputs and the built web app."""
import gzip
import json
import math
from functools import lru_cache
from pathlib import Path
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from .circuit import run

ROOT = Path(__file__).resolve().parent.parent
MODELS = [
    dict(key="rule", name="Latest-risk rule", final="Rule", role="Main alert",
         about="Assumes the risk in the latest warning will not change."),
    dict(key="mlp", name="Neural network, same 8 features", final="Neural network: after", role="Classical, improved",
         about="Small network given the same inputs as the quantum model. Alerts only when the rule agrees."),
    dict(key="xgb", name="XGBoost, all features", final="XGBoost, all features: after", role="Classical, improved",
         about="Boosted trees given every available feature, with calibrated probabilities."),
    dict(key="quantum", name="Quantum model", final="Quantum: after", role="Experimental, improved",
         about="8 qubits, 3 layers, simulated exactly. Starts from the latest risk and learns a correction."),
    dict(key="original", name="Original quantum circuit", final=None, role="First version",
         about="The project's first circuit, on its 2 best features."),
]
OLD = dict(key="quantum_old", name="Quantum model, before", final="Quantum: before", role="Before this round", about="The same circuit with the first round's alert threshold.")
FIRST = {"rule": "Latest-risk rule", "mlp": "Best classical, same features", "xgb": "Best classical, all features",
         "quantum": "After: best quantum", "original": "Before: original circuit"}
FIRST_NAMES = {"mlp": "Neural network, same 8 features", "xgb": "XGBoost, all features", "quantum": "Quantum model, first round"}
app = FastAPI(title="QML Space")
app.add_middleware(GZipMiddleware, minimum_size=2000)


@lru_cache(None)
def data(name):
    with gzip.open(ROOT / "api" / "data" / f"{name}.json.gz") as f:
        return json.load(f)


@lru_cache(None)
def result(name):
    return json.loads((ROOT / "results" / name).read_text())


@lru_cache(None)
def index():
    return {e["id"]: i for i, e in enumerate(data("events"))}


def find(event_id):
    if event_id not in index():
        raise HTTPException(404, "No such event")
    return index()[event_id]


def scores(table):
    """One row per method: averages over runs, spread between runs, and the 95% interval from resampling events."""
    keys = dict(recall="recall", precision="precision", f2="f2", pr_auc="pr_auc")
    count = ("caught", "missed", "false_alarms") if "caught" in table["Rule"] else ("tp", "fn", "fp")
    return [{**{k: m[k] for k in ("key", "name", "role", "about")},
             "metrics": {k: dict(mean=t[v][0], sd=t[v][1]) for k, v in keys.items()}, "f2_interval": t["interval"]["f2"],
             "counts": dict(zip(("caught", "missed", "false_alarms"), (t[c][0] for c in count)))}
            for m in [*MODELS[:4], OLD] for t in [table[m["final"]]]]


@app.get("/api/results")
def results():
    cv, new, old = result("confirmation.json"), result("unused_test.json"), result("test_results.json")
    gain = lambda t: {k: dict(gain=v["f2"]["gain"], low=v["f2"]["interval"][0], high=v["f2"]["interval"][1])
                      for k, v in ((m["key"], t["quantum_after_minus"][m["final"]]) for m in [MODELS[0], MODELS[1], MODELS[2], OLD])}
    return dict(unused=dict(events=new["events"], high_risk=new["high_risk"], runs=new["runs"], models=scores(new["scores"]), quantum_minus=gain(new)),
                training=dict(events=cv["events"], high_risk=cv["high_risk"], runs=len(cv["seeds"]), models=scores(cv["scores"]), quantum_minus=gain(cv)),
                first_round=dict(events=old["events"], high_risk=old["high_risk"], runs=5, models=[
                    {**{k: m[k] for k in ("key", "name")}, "name": FIRST_NAMES.get(m["key"], m["name"]), "metrics": {k: dict(mean=v[0], sd=v[1]) for k, v in old["models"][FIRST[m["key"]]].items()}} for m in MODELS]))


@app.get("/api/events")
def events(outcome: str = Query("all", pattern="^(all|high|low)$"),
           rule: str = Query("all", pattern="^(all|alert|clear)$"),
           offset: int = Query(0, ge=0), limit: int = Query(40, ge=1, le=200)):
    rows = [e for e in data("events")
            if (outcome == "all" or e["high_risk"] == (outcome == "high")) and (rule == "all" or e["rule_alert"] == (rule == "alert"))]
    rows.sort(key=lambda e: -e["latest_risk"])
    return dict(total=len(rows), events=[dict(id=e["id"], object_type=e["object_type"], latest_risk=e["latest_risk"],
                                              rule_alert=e["rule_alert"], high_risk=e["high_risk"], warnings=len(e["warnings"]))
                                         for e in rows[offset:offset + limit]])


def show(m):
    return {k: m[k] for k in ("key", "name", "role", "about")}


@app.get("/api/events/{event_id}")
def event(event_id: int):
    e = data("events")[find(event_id)]
    preds = []
    for m in MODELS:
        if m["key"] == "rule":
            preds.append({**show(m), "runs": 1, "alerts": int(e["rule_alert"]), "score": None})
        else:
            s, a = e["scores"][m["key"]], e["alerts"][m["key"]]
            preds.append({**show(m), "runs": len(a), "alerts": sum(a), "score": sum(s) / len(s)})
    return {**{k: e[k] for k in ("id", "object_type", "true_risk", "latest_risk", "high_risk", "geometry", "warnings")},
            "threshold": -6.0, "cutoff_days": 2.0, "predictions": preds}


@app.get("/api/circuit")
def circuit(event_id: int | None = None, run_index: int = Query(0, ge=0, le=9)):
    """A run averages four trained circuits. The first is returned in full; the score uses all four."""
    q = data("quantum")
    c, r = q["config"], q["runs"][run_index]
    i = find(event_id) if event_id is not None else next(k for k, e in enumerate(data("events")) if e["high_risk"])
    above = max(data("events")[i]["latest_risk"], c["floor"]) - c["line"]
    outs = [run(m["inputs"][i], m["weights"], c["angle_range"]) for m in r["circuits"]]
    total = sum(4 * o["stages"][-1][0] + m["start"][0] * above + m["start"][1] for o, m in zip(outs, r["circuits"])) / len(outs)
    start = sum(m["start"][0] * above + m["start"][1] for m in r["circuits"]) / len(outs)
    m, squash = r["circuits"][0], lambda v: 1 / (1 + math.exp(-v))
    return dict(event_id=data("events")[i]["id"], run_index=run_index, runs=len(q["runs"]), circuits=len(outs), qubits=c["n_qubits"], layers=c["layers"],
                parameters=c["n_qubits"] * c["layers"] * 3, features=m["features"], inputs=m["inputs"][i], weights=m["weights"],
                angles=outs[0]["angles"], stages=outs[0]["stages"], start=squash(start), score=squash(total), threshold=squash(r["threshold"]))


@app.get("/api/training")
def training():
    return dict(**json.loads((ROOT / "api" / "data" / "training.json").read_text()), curve=result("quantum_curves.json"))


@app.get("/api/health")
def health():
    return dict(ok=True, events=len(data("events")))


DIST = ROOT / "web" / "dist"
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="web")
