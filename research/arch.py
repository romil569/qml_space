"""The research models V0 to V4 and their classical twins. Reads the app's code in esa/, changes none of it.

A config lists modules: residual, memory (0 or number of warnings), upload (0 or number of features), sure (uncertainty).
Every module starts switched off, so training starts from the version it extends.
"""
import hashlib, json, os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from esa import circuit as qc
from esa.data import HIGH_RISK, read_csv, usable_warnings
from esa.experiment import Prep
from esa.improve import FLOOR, INNER, OUTER, Quantum, dataset

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
CACHE, RESULTS = HERE / "cache", HERE / "results"
CACHE.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
F64 = dict(dtype=torch.float64)
KMAX = 10
CHANNELS = ["risk", "max_risk_estimate", "mahalanobis_distance", "c_sigma_t"]


def sequences(ids):
    """Last KMAX usable warnings per event, oldest first, right-aligned: values, gap since the previous warning, mask, days left."""
    f = CACHE / "sequences.npz"
    if not f.exists():
        c = usable_warnings(read_csv("train_data.csv"))
        c = c[c.event_id.isin(ids)].sort_values(["event_id", "time_to_tca"], ascending=[True, False])
        V = c[CHANNELS].to_numpy(float).copy()
        V[:, :2] = np.maximum(V[:, :2], FLOOR); V[:, 2:] = np.log1p(np.abs(V[:, 2:]))
        t, where = c["time_to_tca"].to_numpy(), c.groupby("event_id").indices
        S, G, M, E = np.zeros((len(ids), KMAX, 4)), np.zeros((len(ids), KMAX)), np.zeros((len(ids), KMAX)), np.zeros(len(ids))
        for i, e in enumerate(ids):
            w = where[e][-KMAX:]; k = len(w)
            v = pd.DataFrame(V[w]).ffill().bfill().to_numpy()
            S[i, -k:], M[i, -k:], E[i] = v, 1, t[w[-1]]
            G[i, -k + 1:] = -np.diff(t[w]) if k > 1 else G[i, -k + 1:]
        np.savez(f, S=S, G=G, M=M, E=E)
    z = np.load(f)
    return {k: z[k] for k in z.files}


def kron4(g):
    """g: (..., 4, 2, 2) -> (..., 16, 16)"""
    k = lambda a, b: torch.einsum("...ij,...kl->...ikjl", a, b).reshape(*a.shape[:-2], a.shape[-1] * b.shape[-1], a.shape[-1] * b.shape[-1])
    return k(k(g[..., 0, :, :], g[..., 1, :, :]), k(g[..., 2, :, :], g[..., 3, :, :]))


SIGN4 = torch.tensor([[1 - 2 * ((i >> (3 - q)) & 1) for q in range(4)] for i in range(16)], **F64)
RING4 = qc.cnot_order(4, ((0, 1), (1, 2), (2, 3), (3, 0)))


def turn(w):
    return qc.rot("z", w[..., 2]) @ qc.rot("y", w[..., 1]) @ qc.rot("z", w[..., 0])


class Circuit(Quantum):
    """V0's circuit; V3 adds learned re-uploads before layers 2 and 3; V4 reads qubit 4 as well as qubit 0."""

    def __init__(self, cfg, entangle=True):
        super().__init__({}, 8)
        self.F, self.entangle = cfg.get("upload", 0), entangle
        if self.F:
            self.scale, self.shift = torch.nn.Parameter(torch.zeros(self.F, **F64)), torch.nn.Parameter(torch.zeros(self.F, **F64))
            with torch.no_grad(): self.scale[:8] = 1
        self.register_buffer("sign4", torch.tensor([1 - 2 * ((i >> 3) & 1) for i in range(256)], **F64))

    def forward(self, x):
        ang = np.pi / 2 * torch.tanh(x / 2)
        if self.F: ang = ang * self.scale + self.shift
        a = ang[:, :8] / 2
        amp = torch.stack([torch.cos(a), torch.sin(a)], -1)
        half = []
        for q in (0, 4):
            v = amp[:, q]
            for j in range(q + 1, q + 4): v = (v[:, :, None] * amp[:, j][:, None, :]).reshape(len(x), -1)
            half.append(v)
        s = (half[0][:, :, None] * half[1][:, None, :]).to(qc.C)
        for l in range(self.L):
            if self.F and l:  # 24 features: one RY upload per gap; 40 features: RY then RZ
                g = qc.rot("y", ang[:, 8 * l:8 * l + 8])
                if self.F == 40: g = qc.rot("z", ang[:, 8 * l + 16:8 * l + 24]) @ g
                s = kron4(g[:, :4]) @ s @ kron4(g[:, 4:]).transpose(1, 2)
            g = turn(self.w[l])
            s = (kron4(g[:4]) @ s @ kron4(g[4:]).T).reshape(len(x), 256)
            s = (s[:, self.perm] if self.entangle else s).reshape(-1, 16, 16)
        p = s.reshape(len(x), 256).abs() ** 2
        return 4 * (p @ self.sign), p @ self.sign4


class Memory(torch.nn.Module):
    """V2's 4-qubit register. Per warning: free evolution for the elapsed time, upload, trainable turn, ring of CNOTs."""

    def __init__(self, entangle=True, clock=True):
        super().__init__()
        P = lambda t: torch.nn.Parameter(t)
        self.scale, self.shift, self.omega = P(torch.ones(4, **F64)), P(torch.zeros(4, **F64)), P(torch.rand(4, **F64))
        self.w, self.last, self.gain = P(2 * np.pi * torch.rand(4, 3, **F64)), P(2 * np.pi * torch.rand(4, 3, **F64)), P(torch.zeros(4, **F64))
        self.entangle, self.clock = entangle, clock

    def forward(self, S, G, M, E):
        s = torch.zeros(len(S), 16, dtype=qc.C); s[:, 0] = 1
        U = turn(self.w)
        up, wait = qc.rot("y", np.pi / 2 * torch.tanh(S / 2) * self.scale + self.shift), G[..., None] * self.omega * (1.0 if self.clock else 0.0)
        A = kron4(U @ up @ qc.rot("z", wait))  # (batch, step, 16, 16)
        for k in range(S.shape[1]):
            n = (A[:, k] @ s[:, :, None])[:, :, 0]
            if self.entangle: n = n[:, RING4]
            s = torch.where(M[:, k, None] > 0, n, s)
        s = (kron4(turn(self.last) @ qc.rot("z", E[:, None] * self.omega * (1.0 if self.clock else 0.0))) @ s[:, :, None])[:, :, 0]
        return (s.abs() ** 2) @ SIGN4 @ self.gain


class Net(torch.nn.Module):
    """Classical twin of the circuit: one hidden layer, about the same number of trainable values."""

    def __init__(self, cfg):
        super().__init__()
        n = cfg.get("upload", 0) or 8
        self.a, self.sure = torch.nn.Linear(n, {8: 7, 24: 5, 40: 4}[n], **F64), None
        self.o = torch.nn.Linear(self.a.out_features, 1, **F64)
        if cfg.get("sure"): self.sure = torch.nn.Linear(self.a.out_features, 1, bias=False, **F64)

    def forward(self, x):
        h = torch.tanh(self.a(x))
        return self.o(h)[:, 0], self.sure(h)[:, 0] if self.sure else h[:, 0]


class Gru(torch.nn.Module):
    """Classical twin of the memory register. The elapsed time is an extra input."""

    def __init__(self):
        super().__init__()
        self.c, self.gain = torch.nn.GRUCell(5, 2, **F64), torch.nn.Parameter(torch.zeros(3, **F64))

    def forward(self, S, G, M, E):
        h = torch.zeros(len(S), 2, **F64)
        for k in range(S.shape[1]):
            h = torch.where(M[:, k, None] > 0, self.c(torch.cat([S[:, k], G[:, k, None]], 1), h), h)
        return torch.cat([h, E[:, None] - 2], 1) @ self.gain


class Model(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        q, e = cfg["kind"] == "quantum", cfg.get("entangle", True)
        self.cfg, self.core = cfg, Circuit(cfg, e) if q else Net(cfg)
        self.ab = torch.nn.Parameter(torch.tensor([1.0, 0.0], **F64)) if cfg.get("residual") else None
        self.mem = (Memory(e, cfg.get("clock", True)) if q else Gru()) if cfg.get("memory") else None
        self.var = torch.nn.Parameter(torch.tensor([0.0, float(cfg["sure"])], **F64)) if cfg.get("sure") else None

    def forward(self, z):
        m, u = self.core(z["x"])
        if self.ab is not None: m = m + self.ab[0] * z["b"] + self.ab[1]
        if self.mem is not None: m = m + self.mem(z["S"], z["G"], z["M"], z["E"])
        if self.var is None: return m, torch.zeros_like(m)
        v = torch.nn.functional.softplus(self.var[0] * u + self.var[1])  # variance of the logit
        return m / torch.sqrt(1 + np.pi * v / 8), v

    def groups(self):
        q, lr = self.cfg["kind"] == "quantum", self.cfg.get("lr", .05)
        old = {id(self.core.w)} | ({id(self.ab)} if self.ab is not None else set()) if q else set()
        base = [p for p in self.parameters() if id(p) in old]
        new = [p for p in self.parameters() if id(p) not in old]
        return ([dict(params=base, lr=.05)] if base else []) + ([dict(params=new, lr=lr, weight_decay=self.cfg.get("decay", 0.0))] if new else [])

    def size(self): return sum(p.numel() for p in self.parameters())


def views(cfg, D, fit):
    """Scaling and feature choice learned on the fitting events only."""
    y, lat = (D["r"] >= HIGH_RISK).astype(int), np.maximum(D["latest"], FLOOR)
    prep = Prep(cfg.get("upload", 0) or 8).fit(D["base"][fit], y[fit])
    k = cfg.get("memory", 0)
    if k:
        S, G, M, E = D["S"][:, -k:], D["G"][:, -k:], D["M"][:, -k:], D["E"]
        seen = S[fit][M[fit] > 0]; mu, sd = seen.mean(0), seen.std(0) + 1e-12
    def view(i):
        z = dict(x=prep.transform(D["base"][i]), b=lat[i] - HIGH_RISK)
        if k:
            g = G[i].copy(); g[:, 0] = 0
            z |= dict(S=(S[i] - mu) / sd * M[i][..., None], G=g, M=M[i], E=E[i])
        return {a: torch.tensor(np.asarray(v, float)) for a, v in z.items()}
    return view


def fit_member(cfg, D, fit, val, seed, make=Model):
    """Same loop as esa/improve.py: balanced batches, 300 steps at most, early stop on average precision."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    y = (D["r"] >= HIGH_RISK).astype(int); view = views(cfg, D, fit)
    Zf, Zv, yf, yv = view(fit), view(val), y[fit], y[val]
    net = make(cfg); opt = torch.optim.Adam(net.groups()); yt = torch.tensor(yf, **F64)
    pos, neg = np.flatnonzero(yf), np.flatnonzero(yf == 0)
    best, keep, bad = -1, None, 0
    for step in range(300):
        i = np.r_[rng.choice(pos, 64), rng.choice(neg, 64), rng.choice(neg, 0)]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net({k: v[i] for k, v in Zf.items()})[0], yt[i])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 10 == 9:
            with torch.no_grad(): s = average_precision_score(yv, net(Zv)[0].numpy())
            if s > best + 1e-6: best, bad, keep = s, 0, {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 10: break
    net.load_state_dict(keep)
    return net, view


def one(cfg, D, seed, fold, member=fit_member):
    y = (D["r"] >= HIGH_RISK).astype(int)
    rest, held = list(StratifiedKFold(OUTER, shuffle=True, random_state=seed).split(y, y))[fold]
    oof, ov, part, out, var, nets = np.full(len(y), np.nan), np.zeros(len(y)), np.full(len(y), -1), [], [], []
    for j, (a, v) in enumerate(StratifiedKFold(INNER, shuffle=True, random_state=seed + 1000).split(rest, y[rest])):
        net, view = member(cfg, D, rest[a], rest[v], seed * 100 + fold * 10 + j)
        with torch.no_grad(): (m, s), (h, hs) = net(view(rest[v])), net(view(held))
        oof[rest[v]], ov[rest[v]], part[rest[v]] = np.asarray(m), np.asarray(s), j
        out.append(np.asarray(h)); var.append(np.asarray(hs))
        nets.append({k: v.numpy() for k, v in net.state_dict().items()} if hasattr(net, "state_dict") else None)
    return dict(seed=seed, fold=fold, rest=rest, held=held, oof=oof[rest], oof_var=ov[rest], part=part[rest], out=np.array(out), var=np.array(var), nets=nets)


def run(cfg, D, seeds, jobs=4, member=fit_member):
    key = hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    path = lambda s: CACHE / f"{key}_{s}.pkl"
    todo = [s for s in seeds if not path(s).exists()]
    got = Parallel(jobs)(delayed(one)(cfg, D, s, f, member) for s in todo for f in range(OUTER))
    for s in todo: pd.to_pickle([g for g in got if g["seed"] == s], path(s))
    return [x for s in seeds for x in pd.read_pickle(path(s))]


def data():
    D = dataset()
    return D | sequences(D["ids"])


V0 = dict(kind="quantum")
V1 = dict(kind="quantum", residual=True)
