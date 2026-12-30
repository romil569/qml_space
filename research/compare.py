"""The other designs from the brief, compared on the tuning seeds only. They cannot replace the main line."""
import json
import numpy as np
import torch
from sklearn.svm import SVC
from esa import circuit as qc
from esa.data import HIGH_RISK
from esa.experiment import Prep
from esa.improve import FLOOR, XGB, decide, judged, table
from .arch import F64, RESULTS, RING4, SIGN4, V1, data, fit_member, kron4, run, turn
from .study import TUNE, alerts, summary


class Mixture(torch.nn.Module):
    """Three 4-qubit circuits; a small gate weighs them for each event."""

    def __init__(self, cfg):
        super().__init__(); P = torch.nn.Parameter
        self.w, self.gate = P(2 * np.pi * torch.rand(3, 3, 4, 3, **F64)), torch.nn.Linear(9, 3, **F64)
        self.ab, self.cfg = P(torch.tensor([1.0, 0.0], **F64)), cfg

    def forward(self, z):
        a = np.pi / 2 * torch.tanh(z["x"] / 2); outs = []
        U = kron4(qc.rot("z", a[:, 4:]) @ qc.rot("y", a[:, :4]))
        for e in range(3):
            s = U[:, :, 0]
            for l in range(3): s = ((U @ s[:, :, None])[:, :, 0] if l else s) @ kron4(turn(self.w[e, l])).T; s = s[:, RING4]
            outs.append(4 * (s.abs() ** 2) @ SIGN4[:, 0])
        g = torch.softmax(self.gate(torch.cat([z["x"], z["b"][:, None]], 1)), 1)
        m = (torch.stack(outs, 1) * g).sum(1) + self.ab[0] * z["b"] + self.ab[1]
        return m, torch.zeros_like(m)

    def groups(self): return [dict(params=self.parameters(), lr=self.cfg["lr"])]


class TensorNet(torch.nn.Module):
    """Matrix product state over 8 features. This is a classical, quantum-inspired method."""

    def __init__(self, cfg):
        super().__init__(); d = cfg["bond"]
        self.A = torch.nn.Parameter(.05 * torch.randn(8, 2, d, d, **F64) + torch.eye(d, **F64) / np.sqrt(2))
        self.end, self.ab, self.cfg = torch.nn.Parameter(.1 * torch.randn(d, **F64)), torch.nn.Parameter(torch.tensor([1.0, 0.0], **F64)), cfg

    def forward(self, z):
        t = np.pi / 4 * (1 + torch.tanh(z["x"] / 2)); f = torch.stack([torch.cos(t), torch.sin(t)], -1) * np.sqrt(2)
        v = torch.ones(len(t), 1, self.A.shape[-1], **F64) / self.A.shape[-1] ** .5
        for i in range(8): v = v @ torch.einsum("bs,sij->bij", f[:, i], self.A[i])
        m = v[:, 0] @ self.end + self.ab[0] * z["b"] + self.ab[1]
        return m, torch.zeros_like(m)

    def groups(self): return [dict(params=self.parameters(), lr=self.cfg["lr"])]


def projected(X, width):
    """Fixed 8-qubit map (two rounds of RY uploads and a CNOT ring); returns X, Y and Z of every qubit."""
    s = qc.zero_state(len(X), 8); a = width * np.pi / 2 * torch.tanh(torch.tensor(X) / 2)
    order = qc.cnot_order(8, tuple([(i, i + 1) for i in range(7)] + [(7, 0)]))
    for r in range(2):
        for q in range(8): s = qc.apply_1q(s, qc.rot("z", a[:, (q + r) % 8]) @ qc.rot("y", a[:, q]), q)
        s = s.reshape(len(X), -1)[:, order].reshape(s.shape)
    out = []
    for q in range(8):
        v = s.movedim(q + 1, 1).reshape(len(X), 2, -1); c = (v[:, 0].conj() * v[:, 1]).sum(1)
        out += [2 * c.real, 2 * c.imag, (v[:, 0].abs() ** 2 - v[:, 1].abs() ** 2).sum(1)]
    return torch.stack(out, 1).numpy()


def torch_member(cfg, D, fit, val, seed): return fit_member(cfg, D, fit, val, seed, dict(mixture=Mixture, tensor=TensorNet)[cfg["kind"]])


def feature_member(cfg, D, fit, val, seed):
    """Projected quantum features into an RBF support vector machine, or into XGBoost beside all classical features."""
    y, b, P8 = (D["r"] >= HIGH_RISK).astype(int), np.maximum(D["latest"], FLOOR) - HIGH_RISK, None
    P8 = Prep(8).fit(D["base"][fit], y[fit]); ratio = (y[fit] == 0).sum() / y[fit].sum()
    if cfg["kind"] == "projected kernel":
        raw = lambda i: projected(P8.transform(D["base"][i]), cfg["width"]); F = raw(fit); mu, sd = F.mean(0), F.std(0) + 1e-9
        view = lambda i: np.c_[(raw(i) - mu) / sd, b[i]]
        est = SVC(C=.0315, gamma=cfg["gamma"]).fit(view(fit), y[fit], sample_weight=np.where(y[fit] == 1, ratio, 1.0))
        return (lambda X: (est.decision_function(X), np.zeros(len(X)))), view
    import xgboost as xgb
    from sklearn.metrics import average_precision_score
    A = Prep(None).fit(D["base"][fit], y[fit])
    view = lambda i: np.c_[A.transform(D["base"][i]), projected(P8.transform(D["base"][i]), cfg["width"])]
    p = dict(XGB["xgb"]); p["eta"] = p.pop("learning_rate"); p |= dict(objective="binary:logistic", disable_default_eval_metric=1, nthread=1, seed=seed)
    bst = xgb.train(p, xgb.DMatrix(view(fit), y[fit]), 600, evals=[(xgb.DMatrix(view(val), y[val]), "v")], custom_metric=lambda q, d: ("ap", average_precision_score(y[val], q)), maximize=True, early_stopping_rounds=50, verbose_eval=False)
    return (lambda X: (bst.predict(xgb.DMatrix(X), output_margin=True, iteration_range=(0, bst.best_iteration + 1)), np.zeros(len(X)))), view


def main():
    D, out = data(), []
    def add(design, part, cfg, t): out.append(dict(design=design, part=part, config=cfg, **summary(t))); print(design, cfg, {k: [round(x, 3) for x in v] for k, v in summary(t).items()}, flush=True)
    add("V1 (reference)", "quantum", V1, alerts(run(V1, D, TUNE), D)[0])
    for w in (.5, 1.0):
        for g in (.005, .04): c = dict(kind="projected kernel", width=w, gamma=g); add("Projected quantum kernel + SVM", "quantum", c, alerts(run(c, D, TUNE, member=feature_member), D)[0])
    add("Classical RBF kernel + SVM", "classical", dict(model="svm"), judged(dict(model="svm", start=True), D, TUNE, "pooled")[0])
    for lr in (.02, .05): c = dict(kind="mixture", lr=lr); add("Mixture of three 4-qubit circuits", "quantum", c, alerts(run(c, D, TUNE, member=torch_member), D)[0])
    for b in (2, 4):
        for lr in (.005, .02): c = dict(kind="tensor", bond=b, lr=lr); add("Tensor network (matrix product state)", "classical, quantum-inspired", c, alerts(run(c, D, TUNE, member=torch_member), D)[0])
    for w in (.5, 1.0):
        c = dict(kind="xgb plus", width=w); add("XGBoost + quantum features", "quantum features", c, table([(x["seed"], x["held"], *decide(x, D, "platt")) for x in run(c, D, TUNE, member=feature_member)], D)[0])
    add("XGBoost, all features (reference)", "classical", dict(model="xgb"), judged(dict(model="xgb", k=None), D, TUNE, "platt")[0])
    json.dump(out, (RESULTS / "other_designs.json").open("w"), indent=1)


if __name__ == "__main__":
    main()
