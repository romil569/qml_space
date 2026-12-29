"""QML Space backend. Serves the frozen Phase 2 models' real outputs and the built web app."""
import gzip
import json
from functools import lru_cache
from pathlib import Path
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from .circuit import run

ROOT = Path(__file__).resolve().parent.parent
MODELS = [
    dict(key="rule", name="Latest-risk rule", source="Latest-risk rule", role="Main alert",
         about="Assumes the risk in the latest warning will not change."),
    dict(key="mlp", name="Neural network, same 8 features", source="Best classical, same features", role="Classical",
         about="Small MLP given the same inputs as the quantum model."),
    dict(key="xgb", name="XGBoost, all features", source="Best classical, all features", role="Classical",
         about="Boosted trees given every available feature."),
    dict(key="quantum", name="Quantum model", source="After: best quantum", role="Experimental",
         about="8 qubits, 3 layers, simulated exactly."),
    dict(key="original", name="Original quantum circuit", source="Before: original circuit", role="Before",
         about="The project's first circuit, on its 2 best features."),
]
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


@app.get("/api/results")
def results():
    t = result("test_results.json")
    return dict(events=t["events"], high_risk=t["high_risk"], seeds=5,
                models=[{**m, "metrics": {k: dict(mean=v[0], sd=v[1]) for k, v in t["models"][m["source"]].items()}} for m in MODELS],
                quantum_minus_other_pr_auc={m["key"]: dict(zip(("median", "low", "high"), t["quantum_minus_other_pr_auc"][m["source"]]))
                                            for m in MODELS if m["source"] in t["quantum_minus_other_pr_auc"]},
                majority_accuracy=1 - t["high_risk"] / t["events"])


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


@app.get("/api/events/{event_id}")
def event(event_id: int):
    e = data("events")[find(event_id)]
    preds = []
    for m in MODELS:
        if m["key"] == "rule":
            preds.append({**m, "runs": 1, "alerts": int(e["rule_alert"]), "score": None})
        else:
            s, a = e["scores"][m["key"]], e["alerts"][m["key"]]
            preds.append({**m, "runs": len(a), "alerts": sum(a), "score": sum(s) / len(s)})
    return {**{k: e[k] for k in ("id", "object_type", "true_risk", "latest_risk", "high_risk", "geometry", "warnings")},
            "threshold": -6.0, "cutoff_days": 2.0, "predictions": preds}


@app.get("/api/circuit")
def circuit(event_id: int | None = None, run_index: int = Query(0, ge=0, le=4)):
    q = data("quantum")
    c, r = q["config"], q["runs"][run_index]
    i = find(event_id) if event_id is not None else next(k for k, e in enumerate(data("events")) if e["high_risk"])
    x = r["inputs"][i]
    return dict(event_id=data("events")[i]["id"], run_index=run_index, qubits=c["n_qubits"], layers=c["layers"],
                parameters=c["n_qubits"] * c["layers"] * 3, features=r["features"], inputs=x, weights=r["weights"],
                threshold=r["threshold"], **run(x, r["weights"], c["angle_range"]))


@app.get("/api/training")
def training():
    return dict(**json.loads((ROOT / "api" / "data" / "training.json").read_text()), curve=result("quantum_curves.json"))


@app.get("/api/health")
def health():
    return dict(ok=True, events=len(data("events")))


DIST = ROOT / "web" / "dist"
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="web")
