"""Export what the app serves: events, per-model scores and alerts, and the quantum weights.

The Phase 2 run did not store thresholds or weights, so this replays its frozen, seeded procedure
and stops unless every score matches results/test_scores.npz. Nothing is chosen or tuned here.
"""
import gzip, json
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from .data import HIGH_RISK, build_events, read_csv
from .experiment import RESULTS, Prep, SEEDS, load
from .metrics import best_threshold
from .models import FIT

OUT = Path(__file__).resolve().parent.parent / "api" / "data"
KEYS = {"Before: original circuit": "original", "After: best quantum": "quantum",
        "Best classical, same features": "mlp", "Best classical, all features": "xgb"}
SERIES = ["time_to_tca", "risk", "max_risk_estimate", "miss_distance", "relative_speed", "mahalanobis_distance"]


def clean(v, nd=4):
    v = float(v)
    return None if not np.isfinite(v) else float(f"{v:.{nd + 3}g}")


def main():
    cfgs = json.loads((RESULTS / "frozen_models.json").read_text())
    ref = np.load(RESULTS / "test_scores.npz")
    Xtr, rtr = load()
    raw = read_csv("test_data.csv")
    Xte, rte = build_events(raw, labels=read_csv("test_data_private.csv").set_index("event_id")["true_risk"])
    Xte = Xte.reindex(columns=Xtr.columns)
    c = [k for k in Xte if k.startswith("c_type_")]
    Xte[c] = Xte[c].fillna(0)
    A, y, B = Xtr.to_numpy(float), (rtr.to_numpy() >= HIGH_RISK).astype(int), Xte.to_numpy(float)
    preds, quantum = {}, []
    for name, key in KEYS.items():
        cfg, S, F = cfgs[name], [], []
        for seed in SEEDS:
            fit, val = next(StratifiedKFold(5, shuffle=True, random_state=seed).split(A, y))
            prep = Prep(cfg.get("k"), cfg.get("select", "auc")).fit(A[fit], y[fit])
            f = FIT[cfg["model"]](cfg, prep.transform(A[fit]), y[fit], prep.transform(A[val]), y[val], seed)
            t = best_threshold(y[val], np.asarray(f(prep.transform(A[val])), float))
            Z = prep.transform(B)
            p = np.asarray(f(Z), float)
            S.append(p); F.append(p >= t)
            if key == "quantum":
                quantum.append(dict(seed=seed, threshold=t, features=[Xtr.columns[i] for i in prep.idx],
                                    weights=f.net.w.detach().numpy().tolist(),
                                    inputs=[[clean(v, 6) for v in r] for r in Z]))
        old = ref[name.replace(" ", "_")]
        assert np.allclose(np.array(S), old, atol=1e-6), f"{name} does not reproduce the Phase 2 scores"
        print(key, "matches the stored Phase 2 scores", flush=True)
        preds[key] = (np.array(S), np.array(F))
    events, g = [], raw.sort_values("time_to_tca", ascending=False).groupby("event_id")
    latest = g.tail(1).set_index("event_id")
    for n, e in enumerate(Xte.index):
        l, w = latest.loc[e], g.get_group(e)
        events.append(dict(
            id=int(e), object_type=str(l["c_object_type"]), true_risk=clean(rte.loc[e]), latest_risk=clean(l["risk"]),
            high_risk=bool(rte.loc[e] >= HIGH_RISK), rule_alert=bool(l["risk"] >= HIGH_RISK),
            scores={k: [clean(v) for v in s[:, n]] for k, (s, _) in preds.items()},
            alerts={k: [bool(v) for v in f[:, n]] for k, (_, f) in preds.items()},
            geometry={k: clean(l[k]) for k in ("t_j2k_sma", "t_j2k_ecc", "t_j2k_inc", "c_j2k_sma", "c_j2k_ecc", "c_j2k_inc",
                                               "relative_position_r", "relative_position_t", "relative_position_n",
                                               "relative_velocity_r", "relative_velocity_t", "relative_velocity_n")},
            warnings=[{k: clean(r[k]) for k in SERIES} for _, r in w.iterrows()]))
    OUT.mkdir(parents=True, exist_ok=True)
    write_training(y)
    for name, obj in (("events", events), ("quantum", dict(config=cfgs["After: best quantum"], runs=quantum))):
        with gzip.GzipFile(OUT / f"{name}.json.gz", "wb", mtime=0) as f:
            f.write(json.dumps(obj, separators=(",", ":")).encode())


def write_training(y):
    (OUT / "training.json").write_text(json.dumps(dict(events=int(len(y)), high_risk=int(y.sum()))))


if __name__ == "__main__":
    main()
