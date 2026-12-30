"""Apply SUCCESS_RULE.md to the kept model, then score it on the already opened ESA test set (marked not clean)."""
import json
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from esa.confirm import f2, interval
from esa.data import HIGH_RISK, build_events, read_csv, usable_warnings
from esa.experiment import load
from esa.improve import DEFAULT, INNER, FLOOR, fit_calibration, fit_member as app_member, judged, rule_runs, soft_threshold, table
from esa.metrics import best_threshold, score
from . import arch
from .study import TEST, alerts

XALL = {**DEFAULT, "model": "xgb", "k": None}


def pairs(y, flags, n=4000):
    """Paired event bootstrap of F2, recall and false alarms, each averaged over seeds."""
    rng, out = np.random.default_rng(0), {k: [] for k in flags}
    for _ in range(n // 200):
        W = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), size=200).astype(np.float32); pos = W @ y.astype(np.float32)
        for k, a in flags.items():
            tp, al = W @ (a & y).T.astype(np.float32), W @ a.T.astype(np.float32)
            out[k].append(np.stack([f2(tp, al - tp, pos[:, None]).mean(1), (tp / pos[:, None]).mean(1), (al - tp).mean(1)], 1))
    return {k: np.concatenate(v) for k, v in out.items()}


def cross_validated(D, cfg, twin):
    y, n = D["r"] >= HIGH_RISK, len(D["r"]); got = {}
    got["Our model"] = alerts(arch.run(cfg, D, TEST), D); got["Latest-risk rule"] = table(rule_runs(D, TEST, False), D)
    got["XGBoost"] = judged(XALL, D, TEST, "platt"); got["Classical twin"] = alerts(arch.run(twin, D, TEST), D)
    B = pairs(y, {k: a for k, (_, a) in got.items()}); rows, tests = {}, {}
    for k, (t, _) in got.items():
        acc = 1 - (t["fp"] + t["fn"]) / n
        rows[k] = {m: [float(t[m].mean()), float(t[m].std(ddof=1))] for m in ("f2", "recall", "precision", "pr_auc", "tp", "fp", "fn")} | dict(accuracy=[float(acc.mean()), float(acc.std(ddof=1))], f2_interval=interval(B[k][:, 0]))
    size = {"Our model": arch.Model(cfg).size(), "Classical twin": arch.Model(twin).size()}
    for k in ("Latest-risk rule", "XGBoost", "Classical twin"):
        d = B["Our model"] - B[k]; f, r, a = (interval(d[:, i]) for i in range(3)); gain = lambda m: rows["Our model"][m][0] - rows[k][m][0]
        fewer = a[1] < 0 and r[1] >= 0 and gain("recall") >= -.02
        small = k in size and size["Our model"] <= .8 * size[k]
        tests[k] = dict(f2=[gain("f2"), *f], recall=[gain("recall"), *r], false_alarms=[gain("fp"), *a], result="wins" if f[0] > 0 else "loses" if f[1] < 0 else "ties", fewer_false_alarms_at_same_recall=bool(fewer), at_least_20_percent_smaller=bool(small))
    wins = all(t["result"] == "wins" for t in tests.values())
    yellow = wins or all(t["result"] == "wins" or (t["result"] == "ties" and (t["fewer_false_alarms_at_same_recall"] or t["at_least_20_percent_smaller"])) for t in tests.values())
    return dict(rows=rows, tests=tests, values=size, always_safe_accuracy=float((~y).mean()), verdict="YELLOW" if yellow else "RED")


def official_test(D, cfg, twin):
    """The 2,167 official ESA test events. Not clean: this set was opened in round 1. Reported, never used to choose."""
    X, _ = load(); truth = read_csv("test_data_private.csv").set_index("event_id")["true_risk"]
    A, rt = build_events(read_csv("test_data.csv"), labels=truth); A = A.reindex(columns=X.columns)
    A[[c for c in A if c.startswith("c_type_")]] = A[[c for c in A if c.startswith("c_type_")]].fillna(0)
    m, lat = len(D["r"]), A["risk"].to_numpy(float); assert len(A) == 2167
    E = dict(base=np.r_[D["base"], A.to_numpy(float)], r=np.r_[D["r"], np.full(len(A), -30.0)], latest=np.r_[D["latest"], lat])
    if cfg.get("memory") or twin.get("memory"):
        real, arch.read_csv = arch.read_csv, lambda _: read_csv("test_data.csv"); keep, arch.CACHE = arch.CACHE, arch.CACHE / "official"; arch.CACHE.mkdir(exist_ok=True)
        q = arch.sequences(A.index.to_numpy()); arch.read_csv, arch.CACHE = real, keep
        E |= {k: np.r_[D[k], q[k]] for k in q}
    y, new, b = (D["r"] >= HIGH_RISK).astype(int), np.arange(m, m + len(A)), np.maximum(E["latest"], FLOOR) - HIGH_RISK

    def one(name, seed):
        oof, H = np.zeros(m), []
        for j, (a, v) in enumerate(StratifiedKFold(INNER, shuffle=True, random_state=seed + 1000).split(y, y)):
            if name == "XGBoost":
                prep, f = app_member(XALL, D, a, v, seed * 100 + j); oof[v] = f(prep.transform(D["base"][v]), b[v]); H.append(f(prep.transform(E["base"][new]), b[new]))
            else:
                net, view = arch.fit_member(cfg if name == "Our model" else twin, E, a, v, seed * 100 + j)
                with arch.torch.no_grad(): oof[v] = net(view(v))[0].numpy(); H.append(net(view(new))[0].numpy())
        if name == "XGBoost": c = fit_calibration("platt", oof, y); return name, score(rt, np.mean([c(h) for h in H], 0), soft_threshold(c(oof)), lat, HIGH_RISK)
        return name, score(rt, np.mean(H, 0), best_threshold(y, oof), lat, HIGH_RISK)
    got = Parallel(4)(delayed(one)(k, s) for k in ("Our model", "XGBoost", "Classical twin") for s in TEST) + [("Latest-risk rule", score(rt, lat, HIGH_RISK, lat, HIGH_RISK))]
    return {k: {q: [float(np.mean([r[q] for n, r in got if n == k])), float(np.std([r[q] for n, r in got if n == k]))] for q in got[0][1]} for k in dict(got)}


def main():
    D, A = arch.data(), json.load((arch.RESULTS / "ablation.json").open()); k = A["final"]
    out = dict(model=k, config=A["configs"][k], twin_config=A["configs"][k + " twin"], cross_validation=cross_validated(D, A["configs"][k], A["configs"][k + " twin"]))
    print(json.dumps(out, indent=1), flush=True)
    out["official_test_not_clean"] = official_test(D, A["configs"][k], A["configs"][k + " twin"])
    print(json.dumps(out["official_test_not_clean"], indent=0))
    json.dump(out, (arch.RESULTS / "verdict.json").open("w"), indent=1)


if __name__ == "__main__":
    main()
