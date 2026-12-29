"""Run the trained quantum circuit in plain numpy, so the app needs neither PyTorch nor PennyLane."""
import math
import numpy as np


def rot(axis, t):
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c - 1j * s, 0], [0, c + 1j * s]] if axis == "z" else [[c, -s], [s, c]])


def apply(state, gate, q):
    return np.moveaxis(np.tensordot(gate, state, (1, q)), 0, q)


def cnot(state, a, b):
    s = np.moveaxis(state, (a, b), (0, 1)).copy()
    s[1] = s[1, ::-1].copy()
    return np.moveaxis(s, (0, 1), (a, b))


def bloch_z(state):
    p = np.abs(state) ** 2
    return [float(m[0] - m[1]) for m in (p.sum(tuple(k for k in range(p.ndim) if k != q)) for q in range(p.ndim))]


def run(inputs, weights, angle_range):
    """Return the risk score and <Z> of every qubit after encoding and after each layer."""
    w = np.asarray(weights)
    layers, n, _ = w.shape
    angles = [angle_range * math.tanh(x / 2) for x in inputs]
    s = np.zeros((2,) * n, complex)
    s[(0,) * n] = 1
    for q, t in enumerate(angles):
        s = apply(s, rot("y", t), q)
    stages = [bloch_z(s)]
    for l in range(layers):
        for q in range(n):
            for k, a in enumerate("zyz"):
                s = apply(s, rot(a, w[l, q, k]), q)
        for q in range(n):
            s = cnot(s, q, (q + 1) % n)
        stages.append(bloch_z(s))
    return dict(angles=angles, stages=stages, score=1 / (1 + math.exp(-4 * stages[-1][0])))
