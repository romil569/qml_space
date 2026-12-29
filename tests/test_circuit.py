import numpy as np, pennylane as qml, torch
from quantum_model import QuantumClassifier, QuantumSVM
from esa import circuit as c


def test_original_circuit_matches_project():
    m = QuantumClassifier(); x = np.random.default_rng(0).normal(size=(5, 6))
    ref = [(1 - float(m.quantum_circuit(r, m.weights))) / 2 for r in x]
    assert np.allclose(c.original_circuit(torch.tensor(x), torch.tensor(m.weights)).numpy(), ref)


def test_reuploading_matches_pennylane():
    n, L = 4, 3; rng = np.random.default_rng(1); x = rng.normal(size=(3, n)); w = rng.normal(size=(L, n, 3))

    @qml.qnode(qml.device("default.qubit", wires=n))
    def f(v):
        for l in range(L):
            for q in range(n): qml.RY(v[q], wires=q)
            for q in range(n):
                qml.RZ(w[l, q, 0], wires=q); qml.RY(w[l, q, 1], wires=q); qml.RZ(w[l, q, 2], wires=q)
            for q in range(n): qml.CNOT(wires=[q, (q + 1) % n])
        return [qml.expval(qml.PauliZ(q)) for q in range(n)]
    out = c.reuploading_circuit(torch.tensor(x), torch.tensor(w), n, L).numpy()
    assert np.allclose(out, [np.array(f(v), float) for v in x])


def test_quantum_kernel_is_valid():
    X = np.random.default_rng(0).normal(size=(12, 2)); K = QuantumSVM().quantum_kernel(X, X)
    assert np.allclose(np.diag(K), 1) and np.allclose(K, K.T) and np.linalg.eigvalsh(K).min() > -1e-9


def test_original_gradient_matches_project():
    from esa import original
    m = QuantumClassifier(); x = np.array([.7, -1.2])
    g = np.array(qml.grad(m._loss_fn, 1)(x, m.weights, 1))
    assert np.allclose(original.grad(original.embed(x)[0], 1, m.weights, m.n_layers)[0], g)
