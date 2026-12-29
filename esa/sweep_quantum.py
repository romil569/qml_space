"""Improve the quantum model one change at a time. A change is kept if mean CV PR-AUC rises."""
import math
from .experiment import arrays, cached as evaluate, log

START = dict(model="vqc", k=4, n_qubits=4, layers=2, entangle="ring", reupload=False,
             pre="none", post="none", init="uniform", optimizer="adam", lr=0.05, batch=128,
             steps=300, balance="sampler", angle_range=math.pi / 2, select="auc")

GROUPS = [
    ("data", [("6 features / qubits", dict(k=6, n_qubits=6)), ("8 features / qubits", dict(k=8, n_qubits=8)),
              ("PCA instead of selection", dict(select="pca"))]),
    ("encoding", [("data re-uploading", dict(reupload=True)),
                  ("amplitude encoding, 15 features", dict(encoding="amplitude", k=15, n_qubits=4)),
                  ("angle range pi/4", dict(angle_range=math.pi / 4)),
                  ("angle range pi", dict(angle_range=math.pi))]),
    ("circuit", [("1 layer", dict(layers=1)), ("3 layers", dict(layers=3)), ("5 layers", dict(layers=5))]),
    ("circuit", [("no entanglement", dict(entangle="none")), ("linear entanglement", dict(entangle="linear")),
                 ("full entanglement", dict(entangle="full"))]),
    ("hybrid", [("trainable input scale", dict(pre="scale")), ("linear layer before", dict(pre="linear")),
                ("linear layer after", dict(post="linear")),
                ("linear layers before and after", dict(pre="linear", post="linear"))]),
    ("training", [("SMOTE instead of balanced batches", dict(balance="smote")),
                  ("class weights", dict(balance="weights"))]),
    ("training", [("learning rate 0.01", dict(lr=.01)), ("learning rate 0.02", dict(lr=.02)),
                  ("learning rate 0.1", dict(lr=.1))]),
    ("training", [("batch 64", dict(batch=64)), ("batch 256", dict(batch=256))]),
    ("training", [("small-angle start", dict(init="small"))]),
    ("training", [("no early stopping", dict(patience=10**9)), ("600 steps, patience 20", dict(steps=600, patience=20))]),
]


def main():
    data = arrays()
    before = dict(model="original", k=2, select="auc")
    log("before", "original circuit, 2 best features", before, evaluate(before, data))
    best = START
    top = evaluate(best, data); log("start", "angle encoding, 4 qubits, 2 layers", best, top)
    for stage, options in GROUPS:
        winner = None
        for name, change in options:
            cfg = {**best, **change}
            r = evaluate(cfg, data); log(stage, name, cfg, r)
            if r["pr_auc"] > top["pr_auc"]:
                winner, top = (name, cfg), r
        if winner:
            best = winner[1]
            print("   kept:", winner[0], flush=True)
    pure = {**best, "pre": "none", "post": "none"}
    for name, ch in [("pure circuit, Adam", {}), ("pure circuit, SPSA", dict(optimizer="spsa", lr=.2)),
                     ("pure circuit, QNG", dict(optimizer="qng", lr=.05))]:
        cfg = {**pure, **ch}; log("optimizer", name, cfg, evaluate(cfg, data))
    for L, bw, C in [(1, .5, 1.), (2, .5, 1.), (2, .25, 1.), (2, .25, .1)]:
        cfg = dict(model="qkernel", k=best["k"], n_qubits=best["k"] if best["k"] <= 8 else 8, layers=L, bandwidth=bw, C=C)
        log("kernel", f"quantum kernel, {L} layers, bw {bw}, C {C}", cfg, evaluate(cfg, data))
    print("BEST", best)


if __name__ == "__main__":
    main()
