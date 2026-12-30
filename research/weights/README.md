# Trained weights of the architecture study

52 designs, saved exactly as trained by `research/study.py`, `research/compare.py` and `research/analysis.py`. These are
research models. The app does not use them: its own trained circuits are in `api/data/quantum.json.gz`.

Every design was trained 20 times per seed: 5 outer folds, with 4 members in each. Seeds 20 to 22 were used for tuning, 30 to 39 for testing.
No design beat XGBoost, so treat these as a record, not as recommended models.

## Format

Each `.npz` holds `seeds` plus one array per parameter, with the shape `[seed, fold, member, parameter shape]`. No pickles.
`index.json` lists the exact settings of each file. `values_per_model` there includes fixed tables such as the CNOT order, so it is larger than the number of trained values.

## Load

`load.py` rebuilds a network with the code in `research/`:

```bash
python research/weights/load.py V1.npz 30 0      # file, seed, fold. Run from the repository root
```

`load(file, seed, fold, member)` needs no ESA data. Scoring events does, because the input scaling is refitted on the same training events
(`research.arch.views`) and is not stored here. Install `requirements.txt` first.

Checked: for one seed and fold of every file, the rebuilt models give the same outputs as the original runs (difference under 0.000001).

## Files

| File | Seeds | Settings |
| --- | --- | --- |
| `Full_stack_V1+V2+V3+V4.npz` | 30 to 39 | `{"kind": "quantum", "residual": true, "memory": 5, "lr": 0.05, "upload": 24, "sure": -4}` |
| `Full_stack_twin.npz` | 30 to 39 | `{"kind": "twin", "residual": true, "lr": 0.02, "decay": 0.001, "memory": 5, "upload": 24, "sure": -4}` |
| `V0.npz` | 30 to 39 | `{"kind": "quantum"}` |
| `V0_twin.npz` | 20 to 39 | `{"kind": "twin", "lr": 0.02, "decay": 0.0}` |
| `V1.npz` | 20 to 39 | `{"kind": "quantum", "residual": true}` |
| `V1_twin.npz` | 20 to 39 | `{"kind": "twin", "residual": true, "lr": 0.02, "decay": 0.001}` |
| `V2.npz` | 20 to 39 | `{"kind": "quantum", "residual": true, "memory": 5, "lr": 0.02}` |
| `V2_twin.npz` | 20 to 39 | `{"kind": "twin", "residual": true, "lr": 0.02, "decay": 0.001, "memory": 10}` |
| `V3.npz` | 20 to 39 | `{"kind": "quantum", "residual": true, "upload": 24, "lr": 0.02}` |
| `V3_twin.npz` | 20 to 39 | `{"kind": "twin", "residual": true, "lr": 0.005, "decay": 0.001, "upload": 40}` |
| `V4.npz` | 20 to 39 | `{"kind": "quantum", "residual": true, "sure": -4, "lr": 0.05}` |
| `V4_twin.npz` | 20 to 39 | `{"kind": "twin", "residual": true, "lr": 0.02, "decay": 0.001, "sure": -4}` |
| `mixture_lr0.02.npz` | 20 to 22 | `{"kind": "mixture", "lr": 0.02}` |
| `mixture_lr0.05.npz` | 20 to 22 | `{"kind": "mixture", "lr": 0.05}` |
| `quantum_memory10_lr0.02_residual.npz` | 20 to 22 | `{"kind": "quantum", "residual": true, "memory": 10, "lr": 0.02}` |
| `quantum_memory10_lr0.05_residual.npz` | 20 to 22 | `{"kind": "quantum", "residual": true, "memory": 10, "lr": 0.05}` |
| `quantum_memory5_lr0.05_residual.npz` | 20 to 22 | `{"kind": "quantum", "residual": true, "memory": 5, "lr": 0.05}` |
| `quantum_residual_no_entangle.npz` | 30 to 39 | `{"kind": "quantum", "residual": true, "entangle": false}` |
| `quantum_sure-1_lr0.02_residual.npz` | 20 to 22 | `{"kind": "quantum", "residual": true, "sure": -1, "lr": 0.02}` |
| `quantum_sure-1_lr0.05_residual.npz` | 20 to 22 | `{"kind": "quantum", "residual": true, "sure": -1, "lr": 0.05}` |
| `quantum_sure-4_lr0.02_residual.npz` | 20 to 22 | `{"kind": "quantum", "residual": true, "sure": -4, "lr": 0.02}` |
| `quantum_upload24_lr0.05_residual.npz` | 20 to 22 | `{"kind": "quantum", "residual": true, "upload": 24, "lr": 0.05}` |
| `quantum_upload40_lr0.02_residual.npz` | 20 to 22 | `{"kind": "quantum", "residual": true, "upload": 40, "lr": 0.02}` |
| `quantum_upload40_lr0.05_residual.npz` | 20 to 22 | `{"kind": "quantum", "residual": true, "upload": 40, "lr": 0.05}` |
| `sized_qubits10_layers3.npz` | 20 to 22 | `{"kind": "sized", "qubits": 10, "layers": 3}` |
| `sized_qubits2_layers3.npz` | 20 to 22 | `{"kind": "sized", "qubits": 2, "layers": 3}` |
| `sized_qubits4_layers3.npz` | 20 to 22 | `{"kind": "sized", "qubits": 4, "layers": 3}` |
| `sized_qubits6_layers3.npz` | 20 to 22 | `{"kind": "sized", "qubits": 6, "layers": 3}` |
| `sized_qubits8_layers1.npz` | 20 to 22 | `{"kind": "sized", "qubits": 8, "layers": 1}` |
| `sized_qubits8_layers2.npz` | 20 to 22 | `{"kind": "sized", "qubits": 8, "layers": 2}` |
| `sized_qubits8_layers3.npz` | 20 to 22 | `{"kind": "sized", "qubits": 8, "layers": 3}` |
| `sized_qubits8_layers5.npz` | 20 to 22 | `{"kind": "sized", "qubits": 8, "layers": 5}` |
| `sized_qubits8_layers8.npz` | 20 to 22 | `{"kind": "sized", "qubits": 8, "layers": 8}` |
| `tensor_bond2_lr0.005.npz` | 20 to 22 | `{"kind": "tensor", "bond": 2, "lr": 0.005}` |
| `tensor_bond2_lr0.02.npz` | 20 to 22 | `{"kind": "tensor", "bond": 2, "lr": 0.02}` |
| `tensor_bond4_lr0.005.npz` | 20 to 22 | `{"kind": "tensor", "bond": 4, "lr": 0.005}` |
| `tensor_bond4_lr0.02.npz` | 20 to 22 | `{"kind": "tensor", "bond": 4, "lr": 0.02}` |
| `twin_lr0.005_decay0.0.npz` | 20 to 22 | `{"kind": "twin", "lr": 0.005, "decay": 0.0}` |
| `twin_lr0.005_decay0.001.npz` | 20 to 22 | `{"kind": "twin", "lr": 0.005, "decay": 0.001}` |
| `twin_lr0.005_decay0.001_memory10_residual.npz` | 20 to 22 | `{"kind": "twin", "residual": true, "lr": 0.005, "decay": 0.001, "memory": 10}` |
| `twin_lr0.005_decay0.001_memory5_residual.npz` | 20 to 22 | `{"kind": "twin", "residual": true, "lr": 0.005, "decay": 0.001, "memory": 5}` |
| `twin_lr0.005_decay0.001_residual.npz` | 20 to 22 | `{"kind": "twin", "residual": true, "lr": 0.005, "decay": 0.001}` |
| `twin_lr0.005_decay0.001_sure-1_residual.npz` | 20 to 22 | `{"kind": "twin", "residual": true, "lr": 0.005, "decay": 0.001, "sure": -1}` |
| `twin_lr0.005_decay0.001_sure-4_residual.npz` | 20 to 22 | `{"kind": "twin", "residual": true, "lr": 0.005, "decay": 0.001, "sure": -4}` |
| `twin_lr0.005_decay0.001_upload24_residual.npz` | 20 to 22 | `{"kind": "twin", "residual": true, "lr": 0.005, "decay": 0.001, "upload": 24}` |
| `twin_lr0.005_decay0.0_residual.npz` | 20 to 22 | `{"kind": "twin", "residual": true, "lr": 0.005, "decay": 0.0}` |
| `twin_lr0.02_decay0.001.npz` | 20 to 22 | `{"kind": "twin", "lr": 0.02, "decay": 0.001}` |
| `twin_lr0.02_decay0.001_memory5_residual.npz` | 20 to 22 | `{"kind": "twin", "residual": true, "lr": 0.02, "decay": 0.001, "memory": 5}` |
| `twin_lr0.02_decay0.001_sure-1_residual.npz` | 20 to 22 | `{"kind": "twin", "residual": true, "lr": 0.02, "decay": 0.001, "sure": -1}` |
| `twin_lr0.02_decay0.001_upload24_residual.npz` | 20 to 22 | `{"kind": "twin", "residual": true, "lr": 0.02, "decay": 0.001, "upload": 24}` |
| `twin_lr0.02_decay0.001_upload40_residual.npz` | 20 to 22 | `{"kind": "twin", "residual": true, "lr": 0.02, "decay": 0.001, "upload": 40}` |
| `twin_lr0.02_decay0.0_residual.npz` | 20 to 22 | `{"kind": "twin", "residual": true, "lr": 0.02, "decay": 0.0}` |

## No saved weights

These runs kept only predictions, so the models must be retrained:

- `{"kind": "projected kernel", "width": 1.0, "gamma": 0.04}`
- `{"kind": "projected kernel", "width": 0.5, "gamma": 0.04}`
- `{"kind": "xgb plus", "width": 0.5}`
- `{"kind": "xgb plus", "width": 1.0}`
- `{"kind": "projected kernel", "width": 0.5, "gamma": 0.005}`
- `{"kind": "projected kernel", "width": 1.0, "gamma": 0.005}`
- Everything in the last round (`research/last_round/`), including the circuit that corrects XGBoost and QBoost
- XGBoost, SVM, MLP and the improvement rounds in `esa/`, except the app's quantum model

The code and seeds are in the repository. Retraining may differ slightly on another machine.
