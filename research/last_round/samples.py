"""Features at every warning, computed only from that warning and earlier ones, and the samples built from them."""
import numpy as np
import pandas as pd
from esa.data import HIGH_RISK, read_csv
from esa.improve import FLOOR
from ..arch import CACHE, data

OUT = CACHE / "last_round"; OUT.mkdir(exist_ok=True)


def features(names):
    """One row per warning: the same 113 columns as esa.data.build_events, had the forecast been made at that warning."""
    c = read_csv("train_data.csv").sort_values(["event_id", "time_to_tca"], ascending=[True, False]).reset_index(drop=True)
    X = c.drop(columns=["mission_id"]).select_dtypes("number").copy(); X = X.join(pd.get_dummies(c["c_object_type"], prefix="c_type", dtype=float))
    g, r = c.groupby("event_id"), c.groupby("event_id")["risk"]; k = g.cumcount() + 1
    X["n_warnings"], X["risk_max"], X["risk_min"], X["risk_mean"] = k, r.cummax(), r.cummin(), r.cumsum() / k
    X["risk_std"] = r.expanding().std().reset_index(level=0, drop=True).fillna(0)
    X["risk_change"], X["risk_last_step"] = c["risk"] - r.transform("first"), r.diff().fillna(0)
    X["miss_change"] = c["miss_distance"] - g["miss_distance"].transform("first")
    return c[["event_id", "time_to_tca", "risk"]], X.reindex(columns=names, fill_value=0.0).replace([np.inf, -np.inf], np.nan).to_numpy(float)


def build():
    f = OUT / "samples.pkl"
    if f.exists(): return pd.read_pickle(f)
    D = data(); names = D["names"][:D["base"].shape[1]]; c, X = features(names)
    t, r, ev = c["time_to_tca"].to_numpy(), c["risk"].to_numpy(), c["event_id"].to_numpy(); groups = c.groupby("event_id").indices
    place = {e: i for i, e in enumerate(D["ids"])}; S, P = [], []; dropped = 0
    for e, w in groups.items():
        tw, end = t[w], t[w[-1]]; mine = place.get(e, -1)
        if mine < 0 and 1.0 < end < 2.0 and tw[0] >= 2.0: dropped += 1; continue  # the 599
        cuts = [2, 3, 4, 5] if mine >= 0 else [end + d for d in ((2, 3, 4) if tw[0] >= end + 2 else (1,))]
        seen = set()
        for q in cuts:
            ok = np.flatnonzero(tw >= q)
            if len(ok) and ok[-1] not in seen and ok[-1] < len(w) - 1:
                seen.add(ok[-1]); S.append((w[ok[-1]], mine, e, r[w[-1]], (q - 2.0) if mine >= 0 else q - end - 2.0, q == 2 and mine >= 0))
        for a, b in zip(w[:-1], w[1:]):  # pre-training pairs: this warning and the next one's risk
            if t[a] >= 2.0: P.append((a, mine, r[b], t[a] - t[b]))
    S, P = pd.DataFrame(S, columns=["row", "event", "id", "target", "ahead", "main"]), pd.DataFrame(P, columns=["row", "event", "next", "gap"])
    m = S[S.main].sort_values("event"); assert (m.event.to_numpy() == np.arange(len(D["ids"]))).all(), "one main sample per scored event"
    assert np.allclose(np.nan_to_num(X[m.row]), np.nan_to_num(D["base"]), atol=1e-8, rtol=1e-6), "features must match the original ones"
    assert np.allclose(m.target, D["r"]); assert dropped == 599, dropped
    keep = np.unique(np.r_[S.row, P.row]); new = np.full(len(X), -1); new[keep] = np.arange(len(keep)); S["row"], P["row"] = new[S.row], new[P.row]
    out = dict(X=X[keep], risk=r[keep], S=S, P=P); pd.to_pickle(out, f); return out


if __name__ == "__main__":
    o = build(); S, P = o["S"], o["P"]; hi = S.target >= HIGH_RISK
    print("samples", len(S), "main", S.main.sum(), "removed-event samples", (S.event < 0).sum(), "from", S[S.event < 0].id.nunique(), "events")
    print("risky samples", hi.sum(), "risky events", S[hi].id.nunique(), "of them removed", S[hi & (S.event < 0)].id.nunique(), "pairs", len(P))
