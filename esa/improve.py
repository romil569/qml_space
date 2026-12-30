"""Second round of accuracy work. Everything here is cross-validated on the ESA training events.

The ESA test set was opened in the first round, so no choice here uses it. Protocol, fixed before any run:
for each seed, 5 outer folds; inside the other four, 4 inner folds. Each inner model trains on three and stops
early on the fourth, so every event outside the outer fold gets one out-of-fold score. Thresholds, calibration
and stacking use only those scores. The four inner models then score the outer fold.
"""
import hashlib, json, os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.svm import SVC, SVR
from . import circuit as qc
from .data import HIGH_RISK, read_csv, usable_warnings
from .experiment import Prep, load
from .metrics import best_threshold

torch.set_num_threads(1)
CACHE = Path(__file__).resolve().parent.parent / "data" / "esa" / "improve"
FLOOR = -10.0  # risks below this are all "very safe"; treating them alike keeps the change target usable
OUTER, INNER = 5, 4


def trend_features(cdms):
    """How each event's warnings moved over time, using only warnings issued at least 2 days ahead."""
    s = usable_warnings(cdms).sort_values(["event_id", "time_to_tca"], ascending=[True, False])
    rows = {}
    logs = ["miss_distance", "c_sigma_t", "c_sigma_r", "t_sigma_t", "mahalanobis_distance", "c_position_covariance_det"]
    for e, g in s.groupby("event_id"):
        t, r = g["time_to_tca"].to_numpy(), np.maximum(g["risk"].to_numpy(), FLOOR)
        def slope(k, v):  # change per day toward closest approach over the last k warnings
            a, b = t[-k:], v[-k:]
            return 0.0 if len(a) < 2 or np.ptp(a) < 1e-6 else -np.polyfit(a, b, 1)[0]
        f = dict(tr_slope_all=slope(99, r), tr_slope_3=slope(3, r), tr_slope_5=slope(5, r))
        f["tr_ahead"] = np.clip(r[-1] + f["tr_slope_5"] * t[-1], FLOOR, 0)
        w = np.exp(-(t - t[-1]))  # recent warnings count most
        f.update(tr_recent=np.sum(w * r) / w.sum(), tr_share_high=np.mean(r >= HIGH_RISK), tr_share_near=np.mean(r >= HIGH_RISK - 1),
                 tr_max_last3=r[-3:].max(), tr_gap_to_max=r.max() - r[-1], tr_days_since_max=t[np.argmax(r)] - t[-1],
                 tr_jump=np.abs(np.diff(r)).max() if len(r) > 1 else 0.0, tr_rises=np.sum(np.diff(r) > .1), tr_falls=np.sum(np.diff(r) < -.1),
                 tr_room=np.maximum(g["max_risk_estimate"].iloc[-1], FLOOR) - r[-1], tr_span=t[0] - t[-1])
        for c in logs:
            v = np.log1p(np.abs(g[c].to_numpy(float)))
            ok = np.isfinite(v)
            f[f"tr_{c}_change"] = v[ok][-1] - v[ok][0] if ok.any() else np.nan
            f[f"tr_{c}_step"] = v[ok][-1] - v[ok][-2] if ok.sum() > 1 else 0.0
        rows[e] = f
    return pd.DataFrame.from_dict(rows, orient="index")


def dataset():
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / "trend.pkl"
    X, r = load()
    if not f.exists():
        trend_features(read_csv("train_data.csv")).loc[X.index].to_pickle(f)
    T = pd.read_pickle(f)
    return dict(base=X.to_numpy(float), trend=np.c_[X.to_numpy(float), T.to_numpy(float)], r=r.to_numpy(float),
                latest=X["risk"].to_numpy(float), names=list(X.columns) + list(T.columns), ids=X.index.to_numpy())


# --- networks: the quantum circuit and a small classical one share one training loop ---
class Quantum(torch.nn.Module):
    """The frozen 8-qubit, 3-layer ring circuit. Same mathematics as circuit.py, applied four qubits at a time."""

    def __init__(self, cfg, n_in):
        super().__init__()
        self.n, self.L = 8, cfg.get("layers", 3)
        self.w = torch.nn.Parameter(2 * np.pi * torch.rand(self.L, self.n, 3, dtype=torch.float64))
        self.perm = qc.cnot_order(8, tuple([(i, i + 1) for i in range(7)] + [(7, 0)]))
        self.sign = torch.cat([torch.ones(128), -torch.ones(128)]).double()

    def forward(self, x):
        a = np.pi / 2 * torch.tanh(x / 2) / 2
        amp = torch.stack([torch.cos(a), torch.sin(a)], -1)  # RY on |0>, one feature per qubit
        half = []
        for q in (0, 4):
            v = amp[:, q]
            for j in range(q + 1, q + 4):
                v = (v[:, :, None] * amp[:, j][:, None, :]).reshape(len(x), -1)
            half.append(v)
        s = (half[0][:, :, None] * half[1][:, None, :]).to(qc.C)
        for l in range(self.L):
            g = qc.rot("z", self.w[l, :, 2]) @ qc.rot("y", self.w[l, :, 1]) @ qc.rot("z", self.w[l, :, 0])
            A, B = (torch.kron(torch.kron(torch.kron(g[k], g[k + 1]), g[k + 2]), g[k + 3]) for k in (0, 4))
            s = (A @ s @ B.T).reshape(len(x), 256)[:, self.perm].reshape(-1, 16, 16)
        return 4 * ((s.reshape(len(x), 256).abs() ** 2) @ self.sign)


class Small(torch.nn.Module):
    def __init__(self, cfg, n_in):
        super().__init__()
        d = dict(dtype=torch.float64)
        self.f = torch.nn.Sequential(torch.nn.Linear(n_in, 16, **d), torch.nn.ReLU(), torch.nn.Linear(16, 16, **d), torch.nn.ReLU(), torch.nn.Linear(16, 1, **d))

    def forward(self, x):
        return self.f(x)[:, 0]


NET = {"quantum": (Quantum, .05, 0.0), "mlp": (Small, .005, 1e-3)}


def loss_of(cfg, out, y, change):
    if cfg["target"] == "change":
        return torch.nn.functional.smooth_l1_loss(out, change)
    if cfg["loss"] == "f2":  # one minus a smooth F2, so a missed event costs four times a false alarm
        p = torch.sigmoid(out)
        return 1 - 5 * (p * y).sum() / (4 * y.sum() + p.sum() + 1e-9)
    w = 4.0 if cfg["loss"] == "miss4" else 1.0
    return torch.nn.functional.binary_cross_entropy_with_logits(out, y, pos_weight=torch.tensor(w, dtype=torch.float64))


def fit_net(cfg, Xf, yf, df, bf, Xv, yv, bv, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    make, lr, decay = NET[cfg["model"]]
    net, T = make(cfg, Xf.shape[1]), lambda v: torch.tensor(np.asarray(v, float))
    Xf, Xv, yt, dt, bf_, bv_ = T(Xf), T(Xv), T(yf), T(df), T(bf), T(bv)
    pos, neg = np.flatnonzero(yf), np.flatnonzero(yf == 0)
    start = cfg.get("start", False)
    ab = torch.nn.Parameter(torch.tensor([1.0, 0.0], dtype=torch.float64))
    opt = torch.optim.Adam(list(net.parameters()) + ([ab] if start else []), lr=lr, weight_decay=decay)
    head = lambda x, b: net(x) + (ab[0] * b + ab[1] if start else 0) + (0 if cfg["target"] == "class" else 0)
    hard = neg[np.asarray(bf)[neg] >= -1]  # safe events that looked risky
    n_hard = int(64 * cfg.get("hard", 0))
    best, keep, bad = -1, None, 0
    for step in range(300):
        i = np.r_[rng.choice(pos, 64), rng.choice(neg, 64 - n_hard), rng.choice(hard, n_hard)]
        loss = loss_of(cfg, head(Xf[i], bf_[i]), yt[i], dt[i])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 10 == 9:
            with torch.no_grad():
                o = head(Xv, bv_).numpy() + (bv if cfg["target"] == "change" else 0)
            s = average_precision_score(yv, o)
            if s > best + 1e-6:
                best, bad, keep = s, 0, ({k: v.clone() for k, v in net.state_dict().items()}, ab.detach().clone())
            else:
                bad += 1
                if bad >= 10:
                    break
    net.load_state_dict(keep[0]); ab.data = keep[1]

    def predict(X, b):
        with torch.no_grad():
            return head(T(X), T(b)).numpy() + (b if cfg["target"] == "change" else 0)
    predict.net, predict.ab = net, ab
    return predict


XGB = dict(xgb=dict(max_depth=2, learning_rate=0.0066, subsample=.535, colsample_bytree=.908, min_child_weight=2.87, reg_lambda=1.74, scale_pos_weight=2.12))


def fit_classic(cfg, Xf, yf, df, bf, Xv, yv, bv, seed):
    m, change, miss = cfg["model"], cfg["target"] == "change", 4.0 if cfg["loss"] == "miss4" else 1.0
    # A linear or kernel model starts from the rule by getting the latest risk as an extra column.
    add = (lambda X, b: np.c_[X, b]) if cfg.get("start") and m != "xgb" else (lambda X, b: X)
    ratio = (yf == 0).sum() / yf.sum()
    if m == "xgb":
        import xgboost as xgb
        p = dict(XGB["xgb"]); p["scale_pos_weight"] *= miss
        p = {k if k != "learning_rate" else "eta": v for k, v in p.items()}
        if change: p.pop("scale_pos_weight")
        w = np.where(yf == 1, ratio ** .5, 1.0) if change else None  # change target: risky events still need extra weight
        base = lambda b: b if cfg.get("start") else None
        D, V = xgb.DMatrix(Xf, df if change else yf, weight=w, base_margin=base(bf)), xgb.DMatrix(Xv, yv, base_margin=base(bv))
        p |= dict(objective="reg:pseudohubererror" if change else "binary:logistic", disable_default_eval_metric=1, nthread=1, seed=seed)
        ap = lambda pr, d: ("ap", average_precision_score(yv, pr + (bv if change else 0)))
        bst = xgb.train(p, D, 600, evals=[(V, "v")], custom_metric=ap, maximize=True, early_stopping_rounds=50, verbose_eval=False)
        return lambda X, b: bst.predict(xgb.DMatrix(X, base_margin=base(b)), output_margin=True, iteration_range=(0, bst.best_iteration + 1)) + (b if change else 0)
    w = np.where(yf == 1, ratio * miss, 1.0)
    if change:
        est = Ridge(alpha=100.0) if m == "lr" else SVR(C=.03, gamma=.005)
        est.fit(add(Xf, bf), df, sample_weight=w)
        return lambda X, b: est.predict(add(X, b)) + b
    est = LogisticRegression(C=.01, max_iter=2000) if m == "lr" else SVC(C=.0315, gamma=.0049)
    est.fit(add(Xf, bf), yf, sample_weight=w)
    return lambda X, b: est.decision_function(add(X, b))


DEFAULT = dict(target="class", feats="base", loss="plain", start=False, k=8)


def near_features(prep, X, y, near, k):
    Z, q = prep._std(prep._base(X)), y[near] == 1
    n1, R = q.sum(), rankdata(Z[near], axis=0)
    auc = (R[q].sum(0) - n1 * (n1 + 1) / 2) / (n1 * (~q).sum())
    C, chosen = np.abs(np.nan_to_num(np.corrcoef(Z[near].T))), []
    for j in np.argsort(-np.abs(auc - .5)):
        if all(C[j, i] < .9 for i in chosen): chosen.append(j)
        if len(chosen) == k: break
    return np.array(chosen)


def fit_member(cfg, D, fit, val, seed):
    y, lat = (D["r"] >= HIGH_RISK).astype(int), np.maximum(D["latest"], FLOOR)
    X, change, b = D[cfg["feats"]], np.maximum(D["r"], FLOOR) - lat, lat - HIGH_RISK
    if cfg.get("share"):  # learning curve: train on part of the events
        rng = np.random.default_rng(seed)
        fit = np.concatenate([rng.permutation(g)[:round(len(g) * cfg["share"])] for g in (fit[y[fit] == 1], fit[y[fit] == 0])])
    prep = Prep(cfg["k"]).fit(X[fit], y[fit])
    if cfg.get("select") == "near":  # rank features only among events close to or above the alert line
        prep.idx = near_features(prep, X[fit], y[fit], lat[fit] >= HIGH_RISK - 1, cfg["k"])
    if cfg.get("zoom"):  # spread the inputs over events near the line, where the decision is made
        B = prep._base(X[fit])[lat[fit] >= HIGH_RISK - 1]
        prep.mu, prep.sd = B.mean(0), B.std(0) + 1e-12
    f = (fit_net if cfg["model"] in NET else fit_classic)(cfg, prep.transform(X[fit]), y[fit], change[fit], b[fit], prep.transform(X[val]), y[val], b[val], seed)
    return prep, f


def one(cfg, D, seed, fold):
    """Out-of-fold scores for everything outside the held-out fold, and all four models' scores inside it."""
    y, b = (D["r"] >= HIGH_RISK).astype(int), np.maximum(D["latest"], FLOOR) - HIGH_RISK
    X = D[cfg["feats"]]
    rest, held = list(StratifiedKFold(OUTER, shuffle=True, random_state=seed).split(y, y))[fold]
    oof, part, out = np.full(len(y), np.nan), np.full(len(y), -1), []
    for j, (a, v) in enumerate(StratifiedKFold(INNER, shuffle=True, random_state=seed + 1000).split(rest, y[rest])):
        fit, val = rest[a], rest[v]
        prep, f = fit_member(cfg, D, fit, val, seed * 100 + fold * 10 + j)
        oof[val], part[val] = f(prep.transform(X[val]), b[val]), j
        out.append(f(prep.transform(X[held]), b[held]))
    return dict(seed=seed, fold=fold, rest=rest, held=held, oof=oof[rest], part=part[rest], out=np.array(out))


def run(cfg, D, seeds, jobs=4):
    cfg = {**DEFAULT, **cfg}
    todo, res = [], {}
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    for s in seeds:
        f = CACHE / f"{key}_{s}.pkl"
        if f.exists(): res[s] = pd.read_pickle(f)
        else: todo.append(s)
    got = Parallel(jobs)(delayed(one)(cfg, D, s, f) for s in todo for f in range(OUTER))
    for s in todo:
        res[s] = [g for g in got if g["seed"] == s]
        pd.to_pickle(res[s], CACHE / f"{key}_{s}.pkl")
    return [x for s in seeds for x in res[s]]


# --- decisions ---
def soft_threshold(p):
    """Threshold with the best expected F2 when p is a calibrated probability. No labels needed."""
    q = np.sort(p)[::-1]
    f = 5 * np.cumsum(q) / (np.arange(1, len(q) + 1) + 4 * q.sum())
    return float(q[np.argmax(f)])


def fit_calibration(kind, s, y):
    if kind == "platt":
        mu, sd = s.mean(), s.std() + 1e-12
        m = LogisticRegression(C=1e4, max_iter=1000).fit(((s - mu) / sd)[:, None], y)
        return lambda v: m.predict_proba(((v - mu) / sd)[:, None])[:, 1]
    m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y)
    return m.predict


def decide(x, D, how):
    """Turn one outer fold's scores into (score, alert). `how` names the decision step."""
    y, lat = (D["r"] >= HIGH_RISK).astype(int), D["latest"]
    yr, lr, lh, rest, held = y[x["rest"]], lat[x["rest"]], lat[x["held"]], x["rest"], x["held"]
    s, H = x["oof"], x["out"]
    if how == "one fold":  # as in the first round: one model, threshold from its own validation fold
        v = x["part"] == 0
        return H[0], H[0] >= best_threshold(yr[v], s[v])
    if how == "pooled":
        return H.mean(0), H.mean(0) >= best_threshold(yr, s)
    if how in ("platt", "isotonic"):
        c = fit_calibration(how, s, yr)
        p = np.mean([c(h) for h in H], 0)
        return p, p >= soft_threshold(c(s))
    if how in ("either", "both"):  # rule and model alerts joined
        t, R, r0 = best_threshold(yr, s), lh >= HIGH_RISK, lr >= HIGH_RISK
        op = np.logical_or if how == "either" else np.logical_and
        ts = np.quantile(s, np.r_[np.linspace(.5, .99, 50), np.linspace(.99, 1, 40)])
        f2 = lambda a: 5 * (a & (yr == 1)).sum() / max(1, a.sum() + 4 * yr.sum())
        t = max(ts, key=lambda c: f2(op(r0, s >= c)))
        return H.mean(0) + (0 if how == "both" else 0), op(R, H.mean(0) >= t)
    if how == "stack":  # a 3-weight logistic model of the score and the latest risk
        mu, sd = s.mean(), s.std() + 1e-12
        F = lambda v, l: np.c_[(v - mu) / sd, np.maximum(l, FLOOR) - HIGH_RISK, l >= HIGH_RISK]
        m = LogisticRegression(C=1.0, max_iter=1000)
        o = cross_val_predict(m, F(s, lr), yr, cv=StratifiedKFold(5, shuffle=True, random_state=x["seed"]), method="predict_proba")[:, 1]
        m.fit(F(s, lr), yr)
        p = np.mean([m.predict_proba(F(h, lh))[:, 1] for h in H], 0)
        return p, p >= best_threshold(yr, o)
    raise ValueError(how)


def rule_runs(D, seeds, tuned):
    y, L = (D["r"] >= HIGH_RISK).astype(int), D["latest"]
    out = []
    for s in seeds:
        for fold, (rest, held) in enumerate(StratifiedKFold(OUTER, shuffle=True, random_state=s).split(y, y)):
            t = best_threshold(y[rest], L[rest]) if tuned else HIGH_RISK
            out.append((s, held, L[held], L[held] >= t))
    return out


def table(runs, D):
    """Per-seed scores with decisions pooled over the five outer folds, plus each event's alert per seed."""
    y, rows, flags = D["r"] >= HIGH_RISK, [], []
    for s in sorted({x[0] for x in runs}):
        a, ap = np.zeros(len(y), bool), []
        for _, held, p, flag in (x for x in runs if x[0] == s):
            a[held] = flag; ap.append(average_precision_score(y[held], p))
        tp, fp, fn = (a & y).sum(), (a & ~y).sum(), (~a & y).sum()
        rows.append(dict(recall=tp / (tp + fn), precision=tp / max(1, tp + fp), f2=5 * tp / max(1, 5 * tp + 4 * fn + fp), pr_auc=np.mean(ap), tp=tp, fp=fp, fn=fn))
        flags.append(a)
    return pd.DataFrame(rows), np.array(flags)


def judged(cfg, D, seeds, how, jobs=4):
    return table([(x["seed"], x["held"], *decide(x, D, how)) for x in run(cfg, D, seeds, jobs)], D)
