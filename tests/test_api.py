import json
import numpy as np
from fastapi.testclient import TestClient
from api.main import FIRST, MODELS, OLD, ROOT, app, data

c = TestClient(app)
read = lambda n: json.loads((ROOT / "results" / n).read_text())


def test_results_come_from_the_recorded_files():
    r = c.get("/api/results").json()
    for part, file in (("unused", "unused_test.json"), ("training", "confirmation.json")):
        t = read(file)
        for m, src in zip(r[part]["models"], [*MODELS[:4], OLD]):
            for k in ("recall", "precision", "f2", "pr_auc"):
                assert m["metrics"][k]["mean"] == t["scores"][src["final"]][k][0]
        assert r[part]["quantum_minus"]["rule"]["gain"] == t["quantum_after_minus"]["Rule"]["f2"]["gain"]
    t = read("test_results.json")["models"]
    for m in r["first_round"]["models"]:
        assert m["metrics"]["recall"]["mean"] == t[FIRST[m["key"]]]["recall"][0]


def test_counts_add_up():
    r = c.get("/api/results").json()
    for part in ("unused", "training"):
        for m in r[part]["models"]:
            assert np.isclose(m["counts"]["caught"] + m["counts"]["missed"], r[part]["high_risk"])


def test_live_circuit_reproduces_stored_scores_and_alerts():
    for e in data("events")[::200]:
        for r in range(10):
            out = c.get(f"/api/circuit?event_id={e['id']}&run_index={r}").json()
            assert abs(out["score"] - e["scores"]["quantum"][r]) < 1e-3
            assert (out["score"] >= out["threshold"]) == e["alerts"]["quantum"][r]


def test_event_and_errors():
    e = c.get("/api/events?outcome=high&limit=1").json(); assert e["total"] == 150
    d = c.get(f"/api/events/{e['events'][0]['id']}").json()
    assert d["high_risk"] and len(d["predictions"]) == 5 and min(w["time_to_tca"] for w in d["warnings"]) >= 2
    assert [p["runs"] for p in d["predictions"]] == [1, 10, 10, 10, 5]
    assert c.get("/api/events/99999999").status_code == 404
