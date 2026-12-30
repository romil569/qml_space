"""Rebuild a saved research model. Needs the ESA CSV files in data/esa/ (see the main README).

Run from the repository root:  python research/weights/load.py V1.npz 30 0
It prints the averaged logit for the held-out events of that seed and fold.
"""
import json, pathlib, sys
import numpy as np
import torch
sys.path.insert(0, ".")
from research import analysis, arch, compare

HERE = pathlib.Path(__file__).resolve().parent


def build(cfg):
    if cfg["kind"] == "mixture": return compare.Mixture(cfg), cfg
    if cfg["kind"] == "tensor": return compare.TensorNet(cfg), cfg
    if cfg["kind"] == "sized":
        c = {**cfg, "upload": cfg["qubits"]}
        return (analysis.Fast8 if cfg["qubits"] == 8 else analysis.Sized)(c), c
    return arch.Model(cfg), cfg


def load(file, seed, fold, member):
    """The trained network and its settings. No ESA data needed."""
    cfg = next(f["config"] for f in json.load(open(HERE / "index.json"))["files"] if f["file"] == file)
    z = np.load(HERE / file); s = list(z["seeds"]).index(seed)
    net, cfg = build(cfg)
    net.load_state_dict({k: torch.as_tensor(z[k][s, fold, member]) for k in z.files if k != "seeds"})
    return net, cfg


def scores(file, seed, fold, D):
    """Logits of the four members on the held-out events. The input scaling is refitted on the same training events."""
    y = (D["r"] >= arch.HIGH_RISK).astype(int)
    rest, held = list(arch.StratifiedKFold(arch.OUTER, shuffle=True, random_state=seed).split(y, y))[fold]
    out = []
    for j, (a, _) in enumerate(arch.StratifiedKFold(arch.INNER, shuffle=True, random_state=seed + 1000).split(rest, y[rest])):
        net, cfg = load(file, seed, fold, j)
        with torch.no_grad(): out.append(net(arch.views(cfg, D, rest[a])(held))[0].numpy())
    return held, np.array(out)


if __name__ == "__main__":
    held, out = scores(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), arch.data())
    print(len(held), "held-out events; first five mean logits:", out.mean(0)[:5].round(4))
