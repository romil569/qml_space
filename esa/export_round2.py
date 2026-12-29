"""Put the second-round models into the app: their alerts for the app's events, and the quantum weights.

Trains the final recipes exactly as esa/unused_test.py did and stops unless they give the same results on the
unused events. The app's events are the first-round test events. They were already used, so no score is computed here.
"""
import gzip, json
import numpy as np
from joblib import Parallel, delayed
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from .data import HIGH_RISK, build_events, read_csv
from .experiment import RESULTS, load
from .export_app import OUT, clean
from .improve import FLOOR, INNER, dataset, decide, fit_member
from .metrics import best_threshold
from .unused_test import SEEDS, unused

NAMES = {"mlp": "Neural network", "xgb": "XGBoost, all features", "quantum": "Quantum"}


def member(cfg, D, sets, seed, j):
    y = (D["r"] >= HIGH_RISK).astype(int)
    fit, val = list(StratifiedKFold(INNER, shuffle=True, random_state=seed + 1000).split(y, y))[j]
    prep, f = fit_member(cfg, D, fit, val, seed * 100 + j)
    b = lambda d: np.maximum(d["latest"], FLOOR) - HIGH_RISK
    extra = None
    if cfg["model"] == "quantum":
        extra = dict(features=prep.idx.tolist(), weights=f.net.w.detach().numpy().tolist(), start=f.ab.detach().numpy().tolist(), inputs=prep.transform(sets[1]["base"]))
    return seed, j, val, f(prep.transform(D["base"][val]), b(D)[val]), [f(prep.transform(s["base"]), b(s)) for s in sets], extra


def main():
    D, final = dataset(), json.loads((RESULTS / "confirmation.json").read_text())["final"]
    known = json.loads((RESULTS / "unused_test.json").read_text())["scores"]
    X, _ = load()
    U = unused(list(X.columns), X.index)
    raw = read_csv("test_data.csv")
    T, _ = build_events(raw, labels=read_csv("test_data_private.csv").set_index("event_id")["true_risk"])
    T = T.reindex(columns=X.columns)
    c = [k for k in T if k.startswith("c_type_")]; T[c] = T[c].fillna(0)
    A = dict(base=T.to_numpy(float), latest=T["risk"].to_numpy(float), r=np.zeros(len(T)))  # outcomes are not used here
    n = len(D["r"]); y = U["r"] >= HIGH_RISK
    events = json.load(gzip.open(OUT / "events.json.gz"))
    assert [e["id"] for e in events] == T.index.tolist()
    for key, name in NAMES.items():
        cfg, how = final[name]["config"], final[name]["decision"]
        got = Parallel(4)(delayed(member)(cfg, D, (U, A), s, j) for s in SEEDS for j in range(INNER))
        S, F, caught, runs = [], [], [], []
        for s in SEEDS:
            g = sorted((x for x in got if x[0] == s), key=lambda x: x[1])
            oof, part = np.empty(n), np.empty(n, int)
            for _, j, val, o, _, _ in g: oof[val], part[val] = o, j
            res = []
            for i, N in enumerate((U, A)):
                both = {k: np.r_[D[k], N[k]] for k in ("r", "latest")}
                res.append(decide(dict(seed=s, rest=np.arange(n), held=np.arange(n, n + len(N["r"])), oof=oof, part=part, out=np.array([x[4][i] for x in g])), both, how))
            caught.append((res[0][1] & y).sum()); p, a = res[1]
            S.append(expit(p) if key != "xgb" else p); F.append(a)
            if key == "quantum":
                assert how == "pooled"
                runs.append(dict(seed=s, threshold=best_threshold((D["r"] >= HIGH_RISK).astype(int), oof), circuits=[
                    dict(features=[X.columns[i] for i in x[5]["features"]], weights=x[5]["weights"], start=x[5]["start"],
                         inputs=[[clean(v, 3) for v in r] for r in x[5]["inputs"]]) for x in g]))
        assert abs(np.mean(caught) - known[f"{name}: after"]["caught"][0]) < 1e-9, f"{name} does not match the recorded result"
        print(key, "matches the recorded result on the unused events", flush=True)
        for i, e in enumerate(events):
            e["scores"][key], e["alerts"][key] = [clean(v[i]) for v in S], [bool(v[i]) for v in F]
    q = dict(config=dict(n_qubits=8, layers=3, angle_range=np.pi / 2, floor=FLOOR, line=HIGH_RISK), runs=runs)
    for name, obj in (("events", events), ("quantum", q)):
        with gzip.GzipFile(OUT / f"{name}.json.gz", "wb", mtime=0) as f:
            f.write(json.dumps(obj, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
