"""Barren plateau check: how fast does the gradient shrink as qubits and layers grow?"""
import json, math
import torch
from .circuit import reuploading_circuit
from .experiment import RESULTS

if __name__ == "__main__":
    torch.manual_seed(0); out = []
    for n in (2, 4, 6, 8):
        for L in (1, 2, 3, 5, 10):
            g = []
            for _ in range(60):
                w = (2 * math.pi * torch.rand(L, n, 3, dtype=torch.float64)).requires_grad_()
                x = (torch.rand(1, n, dtype=torch.float64) - .5) * math.pi
                g.append(torch.autograd.grad(reuploading_circuit(x, w, n, L)[0, 0], w)[0][0, 0, 1])
            out.append(dict(qubits=n, layers=L, grad_variance=float(torch.stack(g).var())))
            print(out[-1], flush=True)
    RESULTS.mkdir(exist_ok=True); json.dump(out, open(RESULTS / "barren_plateau.json", "w"), indent=1)
