"""Every variant of the last round behind one interface: fit on some events, return scores for any original events."""
import hashlib, json, os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from esa import circuit as qc
from esa.data import HIGH_RISK
from esa.experiment import Prep
from esa.improve import FLOOR, INNER, OUTER, XGB
from ..arch import F64, RING4, SIGN4, Circuit, Net, kron4, turn
from .samples import OUT, build

T = lambda v: torch.tensor(np.asarray(v, float))
bce = torch.nn.functional.binary_cross_entropy_with_logits
huber = torch.nn.functional.smooth_l1_loss
_S = {}


def table_of():
    if not _S: _S.update(build())
    return _S


def pick(fit, extra):
    """Training rows for the chosen events. extra: 0 original, 1 more cutoffs, 2 more cutoffs and removed events."""
    o = table_of(); S = o["S"]; mine = S.event.isin(fit)
    S = S[(mine & S.main) if extra == 0 else mine if extra == 1 else (mine | (S.event < 0))]
    b = np.maximum(o["risk"][S.row], FLOOR) - HIGH_RISK
    return dict(X=o["X"][S.row], b=b, y=(S.target >= HIGH_RISK).to_numpy(int), d=np.maximum(S.target, FLOOR).to_numpy() - HIGH_RISK - b, h=S.ahead.to_numpy(), id=S.id.to_numpy())


def original(D, i):
    b = np.maximum(D["latest"][i], FLOOR) - HIGH_RISK
    return dict(X=D["base"][i], b=b, y=(D["r"][i] >= HIGH_RISK).astype(int), h=np.zeros(len(i)))


# ---------- XGBoost, alone or as the teacher ----------
def xgb_fit(tr, va, seed, value=False):
    import xgboost as xgb
    p = dict(XGB["xgb"]); p["eta"] = p.pop("learning_rate"); own = tr["h"] == 0
    prep, wide = Prep(None).fit(tr["X"][own], tr["y"][own]), tr["h"].any(); f = lambda s: np.c_[prep.transform(s["X"]), s["h"]] if wide else prep.transform(s["X"])
    if value: p.pop("scale_pos_weight")
    p |= dict(objective="reg:pseudohubererror" if value else "binary:logistic", disable_default_eval_metric=1, nthread=1, seed=seed)
    w = np.where(tr["y"] == 1, ((tr["y"] == 0).sum() / tr["y"].sum()) ** .5, 1.0) if value else None  # as in round 2
    plus = va["b"] if value else 0
    m = xgb.train(p, xgb.DMatrix(f(tr), tr["d"] if value else tr["y"], weight=w), 600, evals=[(xgb.DMatrix(f(va), va["y"]), "v")],
                  custom_metric=lambda q, d: ("ap", average_precision_score(va["y"], q + plus)), maximize=True, early_stopping_rounds=50, verbose_eval=False)
    return lambda s: m.predict(xgb.DMatrix(f(s)), output_margin=True, iteration_range=(0, m.best_iteration + 1)) + (s["b"] if value else 0)


def teacher(D, fit, tr, seed, extra):
    """XGBoost logits for the training rows, each from a model that never saw the row's event, and a full model for new events."""
    ids = np.unique(tr["id"]); risky = np.isin(ids, tr["id"][tr["y"] == 1]).astype(int); out = np.empty(len(tr["y"]))
    own = np.isin(tr["id"], D["ids"][fit]) & (tr["h"] == 0)
    for a, v in StratifiedKFold(4, shuffle=True, random_state=seed).split(ids, risky):
        inn, held = np.isin(tr["id"], ids[a]), np.isin(tr["id"], ids[v]); sub = {k: x[inn] for k, x in tr.items()}
        stop = {k: x[held & own] for k, x in tr.items()} if tr["y"][held & own].sum() else {k: x[held] for k, x in tr.items()}
        out[held] = xgb_fit(sub, stop, seed)({k: x[held] for k, x in tr.items()})
    return out


# ---------- V1 with new targets, pre-training, an XGBoost offset or distillation ----------
class Head(torch.nn.Module):
    def __init__(self, kind):
        super().__init__(); P = torch.nn.Parameter
        self.core = Circuit({}) if kind == "quantum" else Net(dict(sure=1))
        self.ab, self.hor, self.val, self.pre = P(T([1.0, 0.0])), P(T(0.0)), P(T([0.0, 0.0, 1.0])), P(T([0.0, 0.0, .5, 0.0]))

    def forward(self, z):
        c, u = self.core(z["x"]); return c + self.ab[0] * z["o"] + self.ab[1] + self.hor * z["h"], self.val[0] * z["b"] + self.val[1] + self.val[2] * u, c


def adam(net, kind, lr):
    """Circuit angles as in V1; the twin keeps its tuned rate and decay."""
    if kind == "quantum": return torch.optim.Adam(net.parameters(), lr=lr)
    return torch.optim.Adam(net.parameters(), lr=lr * .4, weight_decay=1e-3)


def head_fit(cfg, D, fit, val, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); q = cfg["kind"]
    tr, va = pick(fit, cfg.get("extra", 0)), original(D, val)
    prep = Prep(8).fit(D["base"][fit], (D["r"][fit] >= HIGH_RISK).astype(int))
    use, off = cfg.get("xgb"), lambda s: s["b"]
    if use:
        oof, full = teacher(D, fit, tr, seed, cfg.get("extra", 0)), xgb_fit(tr, va, seed)
        if use == "correct": off = full
    view = lambda s, o=None: dict(x=T(prep.transform(s["X"])), b=T(s["b"]), h=T(s["h"]), o=T(off(s) if o is None else o))
    Zf, Zv, y, d = view(tr, oof if use == "correct" else None), view(va), T(tr["y"]), T(tr["d"])
    net, mode, lr = Head(q), cfg.get("learn", "class"), .05
    if cfg.get("pre"):
        o = table_of(); P = o["P"]; P = P[P.event.isin(fit) | (P.event < 0)]
        b = np.maximum(o["risk"][P.row], FLOOR); near = np.flatnonzero(b >= HIGH_RISK - 2); every = np.arange(len(P)); step = T(np.maximum(P.next, FLOOR) - b)
        X, B, G = T(prep.transform(o["X"][P.row])), T(b - HIGH_RISK), T(P.gap); opt = adam(net, q, .05)
        for _ in range(300):
            i = np.r_[rng.choice(near, 128), rng.choice(every, 128)]; c = net.core(X[i])[0]
            loss = huber(net.pre[0] * B[i] + net.pre[1] + net.pre[2] * c + net.pre[3] * G[i], step[i]); opt.zero_grad(); loss.backward(); opt.step()
        lr = .02
    if use == "distill": soft = torch.sigmoid(T(oof) + np.log((tr["y"] == 0).sum() / tr["y"].sum()))  # teacher on the balanced scale
    opt = adam(net, q, lr); pos, neg = np.flatnonzero(tr["y"]), np.flatnonzero(tr["y"] == 0); score = lambda z: (lambda m, v, _: z["b"] + v if mode == "value" else m)(*net(z))
    best, keep, bad = -1, None, 0
    for step_ in range(300):
        i = np.r_[rng.choice(pos, 64), rng.choice(neg, 64)]; m, v, _ = net({k: x[i] for k, x in Zf.items()})
        loss = huber(v, d[i]) if mode == "value" else bce(m, y[i]) + (huber(v, d[i]) if mode == "both" else 0)
        if use == "distill": loss = .5 * bce(m, y[i]) + .5 * bce(m, soft[i])
        opt.zero_grad(); loss.backward(); opt.step()
        if step_ % 10 == 9:
            with torch.no_grad(): s = average_precision_score(va["y"], score(Zv).numpy())
            if s > best + 1e-6: best, bad, keep = s, 0, {k: x.clone() for k, x in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 10: break
    net.load_state_dict(keep)

    def predict(s):
        with torch.no_grad(): return score(view(s)).numpy()
    return predict


# ---------- teams of small circuits ----------
class Tiny(torch.nn.Module):
    """Four qubits, eight features (RY then RZ on each qubit), two trainable layers with a CNOT ring; output in [-1, 1]."""

    def __init__(self, kind):
        super().__init__(); P = torch.nn.Parameter; self.kind = kind
        if kind == "quantum": self.w = P(2 * np.pi * torch.rand(2, 4, 3, **F64))
        else: self.a, self.o = torch.nn.Linear(8, 3, **F64), torch.nn.Linear(3, 1, **F64)

    def forward(self, x):
        if self.kind != "quantum": return torch.tanh(self.o(torch.tanh(self.a(x)))[:, 0])
        a = np.pi / 2 * torch.tanh(x / 2); U = kron4(qc.rot("z", a[:, 4:]) @ qc.rot("y", a[:, :4])); s = U[:, :, 0]
        for l in range(2):
            if l: s = (U @ s[:, :, None])[:, :, 0]
            s = (s @ kron4(turn(self.w[l])).T)[:, RING4]
        return (s.abs() ** 2) @ SIGN4[:, 0]


def groups_of(prep, n, rng):
    """n groups of 8 features that together hold every feature; leftover places go to the features ranked best."""
    f = prep.features; more = n * 8 - f; order = np.r_[rng.permutation(f), np.resize(prep.rank, max(0, more))]
    G = np.empty((n, 8), int); fill = [[] for _ in range(n)]
    for j in order:
        t = min((g for g in range(n) if len(fill[g]) < 8 and j not in fill[g]), key=lambda g: len(fill[g]), default=None)
        t = t if t is not None else min(range(n), key=lambda g: len(fill[g])); fill[t].append(j)
    for g in range(n): G[g] = fill[g][:8]
    return G


def all_features(D, fit):
    y = (D["r"][fit] >= HIGH_RISK).astype(int); prep = Prep(None).fit(D["base"][fit], y); top = Prep(8).fit(D["base"][fit], y)
    prep.features, prep.rank = D["base"].shape[1], np.asarray(top.idx); return prep


def boost_fit(cfg, D, fit, val, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); tr, va, prep = pick(fit, cfg.get("extra", 0)), original(D, val), all_features(D, fit)
    G = groups_of(prep, 16, rng); assert len(np.unique(G)) == prep.features, "every feature is used"
    Xf, Xv, y = T(prep.transform(tr["X"])), T(prep.transform(va["X"])), T(tr["y"]); pos, neg = np.flatnonzero(tr["y"]), np.flatnonzero(tr["y"] == 0)
    w = np.where(tr["y"] == 1, len(neg) / len(pos), 1.0); base = LogisticRegression(C=1.0).fit(np.c_[tr["b"], tr["h"]], tr["y"], sample_weight=w)
    F, V, team, scores = T(base.decision_function(np.c_[tr["b"], tr["h"]])), T(base.decision_function(np.c_[va["b"], va["h"]])), [], []
    scores.append(average_precision_score(va["y"], V.numpy()))
    for g in G:
        net = Tiny(cfg["kind"]); s = torch.nn.Parameter(T([.5, 0.0])); lr = .05 if cfg["kind"] == "quantum" else .02
        opt = torch.optim.Adam(list(net.parameters()) + [s], lr=lr)
        for _ in range(60):
            i = np.r_[rng.choice(pos, 64), rng.choice(neg, 64)]; loss = bce(F[i] + s[0] * net(Xf[i][:, g]) + s[1], y[i]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): F, V = F + .5 * (s[0] * net(Xf[:, g]) + s[1]), V + .5 * (s[0] * net(Xv[:, g]) + s[1])
        team.append((g, net, s.detach())); scores.append(average_precision_score(va["y"], V.numpy()))
    best = int(np.argmax(scores))

    def predict(s_):
        X = T(prep.transform(s_["X"])); m = T(base.decision_function(np.c_[s_["b"], s_["h"]]))
        with torch.no_grad():
            for g, net, s in team[:best]: m = m + .5 * (s[0] * net(X[:, g]) + s[1])
        return m.numpy()
    return predict


def anneal(Q, seed, sweeps=400):
    """Simulated annealing for min w'Qw over 0/1 vectors, 8 starts."""
    rng, n, best, win = np.random.default_rng(seed), len(Q), np.inf, None; O = Q - np.diag(np.diag(Q))
    for _ in range(8):
        w = rng.integers(0, 2, n).astype(float); T0 = np.abs(Q).max() * 2
        for k in range(sweeps):
            t = T0 * .01 ** (k / sweeps)
            for i in rng.permutation(n):
                e = (1 - 2 * w[i]) * (Q[i, i] + 2 * O[i] @ w)
                if e < 0 or rng.random() < np.exp(-e / t): w[i] = 1 - w[i]
        e = w @ Q @ w
        if e < best and w.sum(): best, win = e, w.copy()
    return win


def qboost_fit(cfg, D, fit, val, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); tr, va, prep = pick(fit, cfg.get("extra", 0)), original(D, val), all_features(D, fit)
    G = groups_of(prep, 32, rng); Xf, y = T(prep.transform(tr["X"])), T(tr["y"]); pos, neg = np.flatnonzero(tr["y"]), np.flatnonzero(tr["y"] == 0); B, H = T(tr["b"]), T(tr["h"]); pool = []
    for g in G:
        net = Tiny(cfg["kind"]); s = torch.nn.Parameter(T([1.0, 0.0, 1.0, 0.0])); opt = torch.optim.Adam(list(net.parameters()) + [s], lr=.05 if cfg["kind"] == "quantum" else .02)
        bp, bn = rng.choice(pos, len(pos)), rng.choice(neg, len(neg))  # each learner sees its own bootstrap sample
        for _ in range(60):
            i = np.r_[rng.choice(bp, 64), rng.choice(bn, 64)]; loss = bce(s[0] * B[i] + s[1] + s[2] * net(Xf[i][:, g]) + s[3] * H[i], y[i]); opt.zero_grad(); loss.backward(); opt.step()
        pool.append((g, net, s.detach()))

    def votes(s_):
        X, b, h = T(prep.transform(s_["X"])), T(s_["b"]), T(s_["h"])
        with torch.no_grad(): return np.stack([torch.tanh((s[0] * b + s[1] + s[2] * net(X[:, g]) + s[3] * h) / 2).numpy() for g, net, s in pool], 1)
    A, t = votes(tr), 2.0 * tr["y"] - 1; w = np.where(tr["y"] == 1, .5 / len(pos), .5 / len(neg)); K = len(pool)
    C, r, Av, best = (A * w[:, None]).T @ A, A.T @ (w * t), votes(va), (-1, None)
    for lam in (0.0, .003, .01):  # squared error of (sum of chosen votes) / 8 against the label, plus a price per member
        z = anneal(C / 64 + np.diag(lam - r / 4), seed); s = average_precision_score(va["y"], Av @ z)
        if s > best[0]: best = (s, z)
    return lambda s_: votes(s_) @ best[1] / best[1].sum()


# ---------- fixed random circuits with a trained readout ----------
def reservoir(X, kind, seed):
    """X: (rows, 113) standardised. Five fixed random 8-qubit circuits, three uploads each; X, Y, Z of every qubit and all ZZ pairs."""
    rng = np.random.default_rng(seed); order, out = np.resize(rng.permutation(X.shape[1]), 120).reshape(5, 24), []
    ring = qc.cnot_order(8, tuple([(i, (i + 1) % 8) for i in range(8)])); bit = torch.tensor([[1 - 2 * ((i >> (7 - q)) & 1) for q in range(8)] for i in range(256)], **F64)
    zz = torch.stack([bit[:, i] * bit[:, j] for i in range(8) for j in range(i)], 1); a = np.pi / 2 * torch.tanh(T(X) / 2)
    for g in order:
        if kind != "quantum":
            W, c = T(rng.normal(size=(24, 52)) / 24 ** .5 * 2), T(rng.uniform(-1, 1, 52)); out.append(torch.tanh(a[:, g] @ W + c)); continue
        w, s = T(rng.uniform(0, 2 * np.pi, (3, 8, 3))), torch.zeros(len(X), 256, dtype=qc.C); s[:, 0] = 1
        for l in range(3):
            A = turn(w[l])[None] @ qc.rot("y", a[:, g[8 * l:8 * l + 8]]); s = (kron4(A[:, :4]) @ s.reshape(-1, 16, 16) @ kron4(A[:, 4:]).transpose(1, 2)).reshape(-1, 256)[:, ring]
        p = s.abs() ** 2; out += [p @ bit, p @ zz]
        for q in range(8):
            v = s.reshape(len(X), 2 ** q, 2, -1); c = (v[:, :, 0].conj() * v[:, :, 1]).sum((1, 2)); out += [2 * c.real[:, None], 2 * c.imag[:, None]]
    return torch.cat(out, 1).numpy()


def reservoir_fit(cfg, D, fit, val, seed):
    tr, va, prep = pick(fit, cfg.get("extra", 0)), original(D, val), all_features(D, fit)
    raw = lambda s: np.concatenate([reservoir(prep.transform(s["X"])[i:i + 4000], cfg["kind"], 7) for i in range(0, len(s["b"]), 4000)])
    F = raw(tr); mu, sd = F.mean(0), F.std(0) + 1e-9; f = lambda s, R=None: np.c_[((raw(s) if R is None else R) - mu) / sd, s["b"], s["h"]]
    w = np.where(tr["y"] == 1, (tr["y"] == 0).sum() / tr["y"].sum(), 1.0); A, B, best = f(tr, F), f(va), (-1, None)
    for C in (1e-4, 1e-3, 1e-2):
        m = LogisticRegression(C=C, max_iter=1000).fit(A, tr["y"], sample_weight=w); s = average_precision_score(va["y"], m.decision_function(B))
        if s > best[0]: best = (s, m)
    return lambda s: best[1].decision_function(f(s))


def xgb_alone(cfg, D, fit, val, seed): return xgb_fit(pick(fit, cfg.get("extra", 0)), original(D, val), seed, cfg.get("learn") == "value")


FIT = dict(head=head_fit, boost=boost_fit, qboost=qboost_fit, reservoir=reservoir_fit, xgb=xgb_alone)


def one(cfg, D, seed, fold):
    y = (D["r"] >= HIGH_RISK).astype(int); rest, held = list(StratifiedKFold(OUTER, shuffle=True, random_state=seed).split(y, y))[fold]; oof, part, out = np.empty(len(y)), np.empty(len(y), int), []
    for j, (a, v) in enumerate(StratifiedKFold(INNER, shuffle=True, random_state=seed + 1000).split(rest, y[rest])):
        f = FIT[cfg["design"]](cfg, D, rest[a], rest[v], seed * 100 + fold * 10 + j); oof[rest[v]], part[rest[v]] = f(original(D, rest[v])), j; out.append(f(original(D, held)))
    return dict(seed=seed, fold=fold, rest=rest, held=held, oof=oof[rest], part=part[rest], out=np.array(out))


def run(cfg, D, seeds, jobs=4):
    """Each fold is saved as soon as it is done, so a stop loses at most the folds in progress."""
    key = hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]; path = lambda s, f: OUT / f"{key}_{s}_{f}.pkl"

    def work(s, f):
        if not path(s, f).exists(): pd.to_pickle(one(cfg, D, s, f), path(s, f))
    Parallel(jobs)(delayed(work)(s, f) for s in seeds for f in range(OUTER))
    return [pd.read_pickle(path(s, f)) for s in seeds for f in range(OUTER)]
