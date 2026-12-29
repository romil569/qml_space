import json
import numpy as np
from fastapi.testclient import TestClient
from api.main import MODELS, ROOT, app, data

c = TestClient(app)


def test_results_match_phase_2():
    t = json.loads((ROOT / "results" / "test_results.json").read_text())["models"]
    for m in c.get("/api/results").json()["models"]:
        for k in ("pr_auc", "recall", "precision", "f1"):
            assert m["metrics"][k]["mean"] == t[m["source"]][k][0]


def test_exported_alerts_give_the_reported_recall_and_precision():
    ev = data("events"); y = np.array([e["high_risk"] for e in ev])
    t = json.loads((ROOT / "results" / "test_results.json").read_text())["models"]
    for m in MODELS:
        a = np.array([[e["rule_alert"]] if m["key"] == "rule" else e["alerts"][m["key"]] for e in ev])
        assert np.isclose(np.mean(a[y].mean(0)), t[m["source"]]["recall"][0])
        assert np.isclose(np.mean([y[f].mean() for f in a.T]), t[m["source"]]["precision"][0])


def test_live_circuit_reproduces_stored_scores():
    for e in data("events")[::200]:
        for r in range(5):
            out = c.get(f"/api/circuit?event_id={e['id']}&run_index={r}").json()
            assert abs(out["score"] - e["scores"]["quantum"][r]) < 1e-4


def test_event_and_errors():
    e = c.get("/api/events?outcome=high&limit=1").json(); assert e["total"] == 150
    d = c.get(f"/api/events/{e['events'][0]['id']}").json()
    assert d["high_risk"] and len(d["predictions"]) == 5 and min(w["time_to_tca"] for w in d["warnings"]) >= 2
    assert c.get("/api/events/99999999").status_code == 404
