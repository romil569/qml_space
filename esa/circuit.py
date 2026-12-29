"""Batched exact statevector simulator in PyTorch for the project's circuits.

Same mathematics as PennyLane's default.qubit (tests/test_circuit.py checks this),
but fast enough for repeated cross-validation.
"""
import math
import torch

C = torch.complex128


def apply_1q(state, gate, q):
    """state: (batch, 2, ..., 2); gate: (2, 2) or (batch, 2, 2)."""
    s = state.movedim(q + 1, -1)
    if gate.dim() == 2:
        s = s @ gate.T
    else:
        shape = s.shape
        s = torch.bmm(s.reshape(shape[0], -1, 2), gate.transpose(1, 2)).reshape(shape)
    return s.movedim(-1, q + 1)


def rot(axis, t):
    c, s = torch.cos(t / 2).to(C), torch.sin(t / 2).to(C)
    if axis == "x":
        rows = [c, -1j * s, -1j * s, c]
    elif axis == "y":
        rows = [c, -s, s, c]
    else:
        z = torch.zeros_like(c)
        rows = [c - 1j * s, z, z, c + 1j * s]
    return torch.stack(rows, -1).reshape(*t.shape, 2, 2)


def controlled(state, gate, a, b):
    s0, s1 = state.unbind(a + 1)
    s1 = apply_1q(s1, gate, b if b < a else b - 1)
    return torch.stack([s0, s1], a + 1)


X = torch.tensor([[0, 1], [1, 0]], dtype=C)
Z = torch.tensor([[1, 0], [0, -1]], dtype=C)


def zero_state(batch, n):
    s = torch.zeros((batch,) + (2,) * n, dtype=C)
    s.reshape(batch, -1)[:, 0] = 1
    return s


def expect_z(state, q):
    p = state.abs() ** 2
    p = p.movedim(q + 1, 1).reshape(p.shape[0], 2, -1).sum(-1)
    return p[:, 0] - p[:, 1]


def entangle(state, n, pattern):
    if pattern == "none" or n == 1:
        return state
    pairs = [(i, i + 1) for i in range(n - 1)]
    if pattern == "ring" and n > 2:
        pairs.append((n - 1, 0))
    if pattern == "full":
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    for a, b in pairs:
        state = controlled(state, X, a, b)
    return state


def original_circuit(x, w, n=4, layers=3):
    """The project's first circuit, unchanged: only the first two features set amplitudes."""
    x = x.double()
    amp = x[:, :2] / x[:, :2].norm(dim=1, keepdim=True)
    s = torch.zeros((len(x),) + (2,) * n, dtype=C)
    s[(slice(None),) + (0,) * n] = amp[:, 0].to(C)
    s[(slice(None), 0, 1) + (0,) * (n - 2)] = amp[:, 1].to(C)
    for i in range(x.shape[1]):
        phase = torch.exp(1j * math.pi * x[:, i])
        g = torch.diag_embed(torch.stack([torch.ones_like(phase), phase], -1))
        s = apply_1q(s, g, i % n)
    w = w.reshape(layers, n, 3)
    crx = rot("x", torch.tensor(math.pi / 4, dtype=torch.float64))
    for l in range(layers):
        for q in range(n):
            for k, axis in enumerate("yzx"):
                s = apply_1q(s, rot(axis, w[l, q, k]), q)
        for q in range(n - 1):
            s = controlled(s, X, q, q + 1)
        for q in range(l % 2, n - 1, 2):
            s = controlled(s, Z if l % 2 == 0 else crx, q, q + 1)
    return (1 - expect_z(s, 0)) / 2


def reuploading_circuit(x, w, n, layers, pattern="ring", reupload=True, axis="y"):
    """Angle encoding of one feature per qubit, optionally repeated before every layer.

    Returns <Z> on every qubit, shape (batch, n). w: (layers, n, 3).
    """
    s = zero_state(len(x), n)
    for l in range(layers):
        if l == 0 or reupload:
            for q in range(n):
                s = apply_1q(s, rot(axis, x[:, q].double()), q)
        for q in range(n):
            for k, a in enumerate("zyz"):
                s = apply_1q(s, rot(a, w[l, q, k]), q)
        s = entangle(s, n, pattern)
    return torch.stack([expect_z(s, q) for q in range(n)], 1)
