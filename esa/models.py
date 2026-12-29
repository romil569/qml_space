"""Models under one interface: fit(cfg, Xf, yf, Xv, yv, seed) -> function giving risk scores."""
import math
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from . import circuit as qc, original

torch.set_num_threads(1)


def fit_original(cfg, Xf, yf, Xv, yv, seed):
    from imblearn.over_sampling import SMOTE
    Xs, ys = SMOTE(random_state=42).fit_resample(Xf[:, :2], yf)
    w = original.train(Xs, ys, seed, epochs=cfg.get("epochs", 5))
    return lambda X: original.prob(X[:, :2], w, 3)


def fit_svm(cfg, Xf, yf, Xv, yv, seed):
    m = SVC(C=cfg["C"], gamma=cfg["gamma"], kernel=cfg.get("kernel", "rbf"), class_weight="balanced").fit(Xf, yf)
    return m.decision_function


def fit_xgb(cfg, Xf, yf, Xv, yv, seed):
    from xgboost import XGBClassifier
    p = {k: v for k, v in cfg.items() if k in ("max_depth", "learning_rate", "subsample", "colsample_bytree",
                                               "min_child_weight", "reg_lambda", "scale_pos_weight")}
    m = XGBClassifier(n_estimators=600, early_stopping_rounds=50, eval_metric="aucpr", n_jobs=1,
                      random_state=seed, **p).fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)
    return lambda X: m.predict_proba(X)[:, 1]


def fit_mlp(cfg, Xf, yf, Xv, yv, seed):
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(yf)
    idx = np.r_[np.arange(len(yf)), rng.choice(pos, int(cfg["pos_ratio"] * (len(yf) - len(pos))))]
    m = MLPClassifier(cfg["hidden"], alpha=cfg["alpha"], learning_rate_init=cfg["lr"], batch_size=256,
                      max_iter=1, warm_start=False, random_state=seed)
    best, keep = -1, None
    for _ in range(cfg.get("epochs", 30)):
        o = rng.permutation(idx)
        m.partial_fit(Xf[o], yf[o], classes=[0, 1])
        s = average_precision_score(yv, m.predict_proba(Xv)[:, 1])
        if s > best:
            best, keep = s, ([c.copy() for c in m.coefs_], [b.copy() for b in m.intercepts_])
    m.coefs_, m.intercepts_ = keep
    return lambda X: m.predict_proba(X)[:, 1]


class VQC(torch.nn.Module):
    def __init__(self, cfg, n_in):
        super().__init__()
        self.c, n, L = cfg, cfg["n_qubits"], cfg["layers"]
        D = dict(dtype=torch.float64)
        w = {"uniform": lambda: 2 * math.pi * torch.rand(L, n, 3, **D),
             "small": lambda: 0.1 * torch.randn(L, n, 3, **D)}[cfg["init"]]()
        self.w = torch.nn.Parameter(w)
        self.pre = torch.nn.Linear(n_in, n, **D) if cfg["pre"] == "linear" else None
        self.scale = torch.nn.Parameter(torch.ones(n, **D)) if cfg["pre"] == "scale" else None
        self.post = torch.nn.Linear(n, 1, **D) if cfg["post"] == "linear" else None

    def z(self, x):
        c, n = self.c, self.c["n_qubits"]
        if c["encoding"] == "amplitude":
            v = torch.cat([x, torch.full((len(x), 1), 1.0, dtype=x.dtype)], 1)
            v = torch.nn.functional.pad(v, (0, 2 ** n - v.shape[1]))
            s = (v / v.norm(dim=1, keepdim=True)).to(qc.C).reshape((len(x),) + (2,) * n)
            for l in range(c["layers"]):
                for q in range(n):
                    for k, a in enumerate("zyz"):
                        s = qc.apply_1q(s, qc.rot(a, self.w[l, q, k]), q)
                s = qc.entangle(s, n, c["entangle"])
            return torch.stack([qc.expect_z(s, q) for q in range(n)], 1)
        if self.pre is not None:
            x = self.pre(x)
        x = c["angle_range"] * torch.tanh(x / 2)
        if self.scale is not None:
            x = x * self.scale
        return qc.reuploading_circuit(x, self.w, n, c["layers"], c["entangle"], c["reupload"])

    def forward(self, x):
        z = self.z(x)
        return self.post(z)[:, 0] if self.post is not None else 4 * z[:, 0]


QDEFAULT = dict(n_qubits=4, layers=2, entangle="ring", reupload=False, encoding="angle",
                angle_range=math.pi / 2, pre="none", post="none", init="uniform", optimizer="adam",
                lr=0.05, batch=128, steps=300, patience=10, balance="sampler", weight_decay=0.0)


def qng_step(net, x, y, lr):
    """Natural gradient with the Fubini-Study metric averaged over a few inputs."""
    loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x), y)
    g = torch.autograd.grad(loss, net.w)[0].reshape(-1)
    c = net.c
    ang = c["angle_range"] * torch.tanh(x[:8] / 2)

    def state(w):
        s = qc.zero_state(len(ang), c["n_qubits"])
        for l in range(c["layers"]):
            if l == 0 or c["reupload"]:
                for q in range(c["n_qubits"]):
                    s = qc.apply_1q(s, qc.rot("y", ang[:, q]), q)
            for q in range(c["n_qubits"]):
                for k, a in enumerate("zyz"):
                    s = qc.apply_1q(s, qc.rot(a, w[l, q, k]), q)
            s = qc.entangle(s, c["n_qubits"], c["entangle"])
        return torch.view_as_real(s.reshape(len(ang), -1))
    J = torch.view_as_complex(torch.func.jacfwd(state)(net.w.detach()).reshape(len(ang), -1, 2, g.numel())
                              .movedim(2, -1).contiguous())
    psi = torch.view_as_complex(state(net.w.detach()))
    F = torch.einsum("bdi,bdj->bij", J.conj(), J)
    o = torch.einsum("bd,bdi->bi", psi.conj(), J)
    F = (F - torch.einsum("bi,bj->bij", o.conj(), o)).real.mean(0)
    with torch.no_grad():
        net.w -= lr * torch.linalg.solve(F + 0.01 * torch.eye(len(F), dtype=F.dtype), g).reshape(net.w.shape)


def fit_vqc(cfg, Xf, yf, Xv, yv, seed, history=None):
    cfg = {**QDEFAULT, **cfg}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if cfg["balance"] == "smote":
        from imblearn.over_sampling import SMOTE
        Xf, yf = SMOTE(random_state=seed).fit_resample(Xf, yf)
    Xf, Xv = torch.tensor(Xf, dtype=torch.float64), torch.tensor(Xv, dtype=torch.float64)
    yt = torch.tensor(yf, dtype=torch.float64)
    pos, neg = np.flatnonzero(yf), np.flatnonzero(yf == 0)
    net = VQC(cfg, Xf.shape[1])
    params = list(net.parameters())
    opt = torch.optim.Adam(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    best, keep, bad = -1, None, 0
    for step in range(cfg["steps"]):
        if cfg["balance"] == "weights":
            i = rng.integers(len(yf), size=cfg["batch"])
        else:
            h = cfg["batch"] // 2
            i = np.r_[rng.choice(pos, h), rng.choice(neg, h)]
        x, y = Xf[i], yt[i]
        if cfg["optimizer"] == "adam":
            pw = torch.tensor(len(neg) / len(pos)) if cfg["balance"] == "weights" else None
            loss = bce(net(x), y, pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
        elif cfg["optimizer"] == "qng":
            qng_step(net, x, y, cfg["lr"])
        else:  # SPSA
            with torch.no_grad():
                a, c = cfg["lr"] / (step + 20) ** 0.602 * 20 ** 0.602, 0.1 / (step + 1) ** 0.101
                d = [torch.tensor(rng.choice([-1.0, 1.0], p.shape), dtype=p.dtype) for p in params]
                for p, e in zip(params, d): p += c * e
                up = bce(net(x), y)
                for p, e in zip(params, d): p -= 2 * c * e
                g = (up - bce(net(x), y)) / (2 * c)
                for p, e in zip(params, d): p += c * e - a * g * e
        if step % 10 == 9:
            with torch.no_grad():
                s = average_precision_score(yv, net(Xv).numpy())
                if history is not None:
                    j = np.r_[pos, neg[:: max(1, len(neg) // 1000)]]
                    wv = torch.tensor(np.where(yv, .5 / yv.sum(), .5 / (len(yv) - yv.sum())))
                    wj = torch.tensor(np.where(yf[j], .5 / len(pos), .5 / (len(j) - len(pos))))
                    history.append(dict(step=step + 1, val_pr_auc=float(s),
                                        train_loss=float((wj * bce(net(Xf[j]), yt[j], reduction="none")).sum()),
                                        val_loss=float((wv * bce(net(Xv), torch.tensor(yv, dtype=torch.float64),
                                                                 reduction="none")).sum())))
            if s > best + 1e-6:
                best, bad, keep = s, 0, {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    break
    net.load_state_dict(keep)

    def predict(X):
        with torch.no_grad():
            return torch.sigmoid(net(torch.tensor(np.asarray(X), dtype=torch.float64))).numpy()
    predict.net = net
    return predict


def fit_qkernel(cfg, Xf, yf, Xv, yv, seed):
    """SVM on the fidelity kernel of a fixed data re-uploading circuit."""
    n, L = cfg["n_qubits"], cfg["layers"]
    w = 2 * math.pi * torch.rand(L, n, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

    def states(X):
        x = cfg["bandwidth"] * torch.tensor(X[:, :n], dtype=torch.float64)
        s = qc.zero_state(len(x), n)
        for l in range(L):
            for q in range(n):
                s = qc.apply_1q(s, qc.rot("y", x[:, q]), q)
                s = qc.apply_1q(s, qc.rot("z", w[l, q, 0]), q)
            s = qc.entangle(s, n, "ring")
        return s.reshape(len(x), -1).numpy()
    A = states(Xf)
    k = lambda B: np.abs(B.conj() @ A.T) ** 2
    m = SVC(C=cfg["C"], kernel="precomputed", class_weight="balanced").fit(k(A), yf)
    return lambda X: m.decision_function(k(states(X)))


FIT = dict(original=fit_original, svm=fit_svm, xgb=fit_xgb, mlp=fit_mlp, vqc=fit_vqc, qkernel=fit_qkernel)
