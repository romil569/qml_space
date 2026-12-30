"""Trainability, size, noise and extra ablations. Tuning seeds only, except noise, which re-scores the saved test-seed models."""
import json, sys
import numpy as np
import torch
from esa import circuit as qc
from esa.data import HIGH_RISK
from esa.improve import FLOOR, StratifiedKFold, INNER, OUTER, decide
from .arch import F64, RESULTS, V1, Circuit, Memory, Model, data, fit_member, run, views
from .study import TEST, TUNE, alerts, summary


class Sized(torch.nn.Module):
    """V1 with any number of qubits and layers, on the general simulator."""

    def __init__(self, cfg):
        super().__init__(); self.n, self.L, self.cfg = cfg["qubits"], cfg["layers"], cfg
        self.w, self.ab = torch.nn.Parameter(2 * np.pi * torch.rand(self.L, self.n, 3, **F64)), torch.nn.Parameter(torch.tensor([1.0, 0.0], **F64))
        self.order = qc.cnot_order(self.n, tuple([(i, (i + 1) % self.n) for i in range(self.n)]))

    def raw(self, x, everywhere=False):
        s = qc.zero_state(len(x), self.n); a = np.pi / 2 * torch.tanh(x / 2)
        for q in range(self.n): s = qc.apply_1q(s, qc.rot("y", a[:, q]), q)
        for l in range(self.L):
            for q in range(self.n): s = qc.apply_1q(s, qc.rot("z", self.w[l, q, 2]) @ qc.rot("y", self.w[l, q, 1]) @ qc.rot("z", self.w[l, q, 0]), q)
            s = s.reshape(len(x), -1)[:, self.order].reshape(s.shape)
        if everywhere:  # global readout, all qubits at once, for the trainability comparison
            p = s.reshape(len(x), -1).abs() ** 2
            sign = torch.tensor([1.0 - 2 * (bin(i).count("1") % 2) for i in range(p.shape[1])], **F64)
            return p @ sign
        return qc.expect_z(s, 0)

    def forward(self, z):
        m = 4 * self.raw(z["x"]) + self.ab[0] * z["b"] + self.ab[1]
        return m, torch.zeros_like(m)

    def groups(self): return [dict(params=self.parameters(), lr=.05)]


class Fast8(Model):
    """The same model at 8 qubits on the fast simulator; checked against Sized in main."""

    def __init__(self, cfg):
        super().__init__(dict(kind="quantum", residual=True)); self.cfg = {**self.cfg, **cfg, "kind": "quantum"}; self.core.L = cfg["layers"]
        self.core.w = torch.nn.Parameter(2 * np.pi * torch.rand(cfg["layers"], 8, 3, **F64))


def check_fast():
    a, b, x = Sized(dict(qubits=8, layers=5)), Fast8(dict(qubits=8, layers=5)), dict(x=torch.randn(6, 8, **F64), b=torch.randn(6, **F64))
    b.core.w.data = a.w.data.clone(); assert torch.allclose(a(x)[0], b(x)[0]), "fast and general simulators disagree"


def sized_member(cfg, D, fit, val, seed):
    net, view = fit_member({**cfg, "upload": cfg["qubits"]}, D, fit, val, seed, Fast8 if cfg["qubits"] == 8 else Sized)
    return net, view


def trainability(D, draws=100):
    """Variance over random starts of one gradient entry (middle turn, first layer, qubit 0), on real standardised events."""
    fit = np.arange(len(D["r"])); x = views(dict(upload=14), D, fit)(fit)["x"]; rng = np.random.default_rng(0); rows = []
    for everywhere in (False, True):
        for L in (3, 10):
            for n in (2, 4, 6, 8, 10, 12):
                g = []
                for d in range(draws):
                    torch.manual_seed(d); net = Sized(dict(qubits=n, layers=L)); e = torch.tensor(rng.choice(len(x), 1))
                    net.raw(x[e][:, :n], everywhere).sum().backward(); g.append(float(net.w.grad[0, 0, 1]))
                rows.append(dict(readout="all qubits" if everywhere else "one qubit", layers=L, qubits=n, variance=float(np.var(g)))); print(rows[-1], flush=True)
    mem = []
    z = views(dict(memory=10), D, fit)(fit); long = np.flatnonzero(z["M"].numpy().sum(1) == 10)
    for k in (1, 2, 5, 10):
        g = []
        for d in range(draws):
            torch.manual_seed(d); net = Memory(); net.gain.data = torch.tensor([1.0, 0, 0, 0], **F64); e = torch.tensor(rng.choice(long, 1))
            net(z["S"][e][:, -k:], z["G"][e][:, -k:], z["M"][e][:, -k:], z["E"][e]).sum().backward(); g.append(float(net.w.grad[0, 1]))
        mem.append(dict(warnings=k, variance=float(np.var(g))))
    print(mem); return dict(circuit=rows, memory=mem)


def sizes(D):
    check_fast(); rows = []
    for n, L in ((2, 3), (4, 3), (6, 3), (8, 3), (10, 3), (8, 1), (8, 2), (8, 5), (8, 8)):
        c = dict(kind="sized", qubits=n, layers=L); t, _ = alerts(run(c, D, TUNE, member=sized_member), D)
        rows.append(dict(qubits=n, layers=L, values=3 * n * L + 2, cnots=n * L, **summary(t))); print(n, L, rows[-1]["f2"], rows[-1]["pr_auc"], flush=True)
    return rows


# --- noise on V1: work backwards from the measurement, so one noisy observable serves every event ---
PAULI = [torch.eye(2, dtype=qc.C), torch.tensor([[0, 1], [1, 0]], dtype=qc.C), torch.tensor([[0, -1j], [1j, 0]], dtype=qc.C), torch.tensor([[1, 0], [0, -1]], dtype=qc.C)]


def on_qubit(O, q, G, n=8):
    """G^dagger O G for a one-qubit matrix G."""
    T = O.reshape(2 ** q, 2, 2 ** (n - q - 1), 2 ** q, 2, 2 ** (n - q - 1))
    return torch.einsum("ba,xbyzcw,cd->xayzdw", G.conj(), T, G).reshape(O.shape)


def fade(O, q, p, n=8):
    """One-qubit depolarising channel with error probability p, in the Heisenberg picture."""
    return (1 - p) * O + p / 3 * sum(on_qubit(O, q, P, n) for P in PAULI[1:])


def noisy_observable(w, p1, p2, flip):
    n = 8; sign = torch.tensor([1.0 - 2 * (i >> 7) for i in range(256)], **F64); O = torch.diag(sign * (1 - 2 * flip)).to(qc.C)
    for l in reversed(range(3)):
        for a in reversed(range(8)):  # each CNOT is followed by a depolarising error on both of its qubits
            b = (a + 1) % 8
            for q in (a, b): O = fade(O, q, p2)
            i = np.arange(256); j = torch.tensor(np.where((i >> (7 - a)) & 1, i ^ (1 << (7 - b)), i)); O = O[j][:, j]
        for q in range(8):
            O = fade(O, q, p1)
            O = on_qubit(O, q, qc.rot("z", w[l, q, 2]) @ qc.rot("y", w[l, q, 1]) @ qc.rot("z", w[l, q, 0]))
    for q in range(8): O = fade(O, q, p1)  # the upload gates
    return O


def noise(D, seeds):
    y, runs = (D["r"] >= HIGH_RISK).astype(int), run(V1, D, TEST)
    runs = [x for x in runs if x["seed"] in seeds]
    levels = [("no noise", 0, 0, 0, None), ("1,000 shots", 0, 0, 0, 1000), ("100 shots", 0, 0, 0, 100)] + [(f"gate errors {g:.1%} (two-qubit)", g / 10, g, g, s) for g in (.001, .005, .01, .03) for s in (1000,)]
    out, rng = [], np.random.default_rng(0)
    for name, p1, p2, flip, shots in levels:
        for retune in ((True, False) if name != "no noise" else (True,)):
            new, clean = [], []
            state = rng.bit_generator.state
            for x in runs:
                oof, H = np.zeros(len(x["rest"])), []
                for j, (a, v) in enumerate(StratifiedKFold(INNER, shuffle=True, random_state=x["seed"] + 1000).split(x["rest"], y[x["rest"]])):
                    view, P = views(V1, D, x["rest"][a]), x["nets"][j]
                    O = noisy_observable(torch.tensor(P["core.w"]), p1, p2, flip)
                    def score(i):
                        z = view(i); a_ = np.pi / 2 * torch.tanh(z["x"] / 2) / 2; amp = torch.stack([torch.cos(a_), torch.sin(a_)], -1); s = amp[:, 0]
                        for q in range(1, 8): s = (s[:, :, None] * amp[:, q][:, None, :]).reshape(len(s), -1)
                        e = ((s @ O.real) * s).sum(1).numpy().clip(-1, 1)
                        if shots: e = 2 * rng.binomial(shots, (1 + e) / 2) / shots - 1
                        return 4 * e + P["ab"][0] * z["b"].numpy() + P["ab"][1]
                    oof[v] = score(x["rest"][v]); H.append(score(x["held"]))
                if name == "no noise": assert np.allclose(oof, x["oof"]) and np.allclose(H, x["out"]), "noise model must match the exact circuit"
                new.append({**x, "oof": oof if retune else x["oof"], "out": np.array(H)})
            t, _ = alerts(new, D)
            out.append(dict(level=name, shots=shots, p1=p1, p2=p2, readout=flip, threshold="reset under noise" if retune else "kept from the clean model", **summary(t))); print(name, retune, out[-1]["f2"], out[-1]["pr_auc"], flush=True)
    return out


def entangling(D):
    rows = []
    for k, c in (("V1", V1), ("V1 without CNOTs", dict(V1, entangle=False))):
        t, a = alerts(run(c, D, TEST), D); rows.append((k, t, a))
    from esa.confirm import boot, interval
    B = boot(D["r"] >= -6, {k: a for k, _, a in rows}); d = B["V1"][:, 0] - B["V1 without CNOTs"][:, 0]
    out = {k: summary(t) for k, t, _ in rows} | dict(gain_from_cnots=[float(rows[0][1]["f2"].mean() - rows[1][1]["f2"].mean()), *interval(d)]); print(out); return out


if __name__ == "__main__":
    D = data(); f = RESULTS / "analysis.json"; res = json.load(f.open()) if f.exists() else {}
    for part in sys.argv[1:] or ["trainability", "entangling", "sizes", "noise"]:
        res[part] = dict(trainability=trainability, entangling=entangling, sizes=sizes, noise=lambda D: noise(D, range(30, 33)))[part](D)
        json.dump(res, f.open("w"), indent=1)
