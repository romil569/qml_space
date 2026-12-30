# Quantum Satellite Collision Detector

An advanced quantum machine learning system for detecting satellite collision risks using real orbital mechanics, variational quantum circuits, and quantum kernel methods.

## Space app

Fly the solar system in 3D and compare the models on real ESA close approaches. The results come from
the recorded model runs. The quantum model is experimental and does not beat the simple rule.

### Windows, ready-to-run package

1. Install Python 3.13 from https://www.python.org/downloads/.
2. Unzip the package and double-click `start-windows.bat`. The first start needs internet for about a minute.
3. Your browser opens at http://127.0.0.1:8000. Close the black window to stop the app.

Under **Display**, pick Low, High or Ultra. If the 3D view is slow, choose Low, or open
http://127.0.0.1:8000/?mode=2d for the simple 2D version.

### From the source code

Needs Python 3.13 and Node 22 or later.

```bash
pip install -r requirements-app.txt
cd web && npm ci && npm run build && cd ..
python -m api
```

### Deep space

**Fly to** also lists 13 nebulae, galaxies and deep fields. Each one is a real Webb, Hubble, Chandra or Spitzer photo turned
into a 3D scene you can fly through. **Space Gallery** shows the original photos full screen with credits and source links.
**Photo mode** (or the P key) hides the interface. Press **Take photo** or Enter to save a PNG in your Downloads folder.

The gallery photos are in `web/public/gallery` and the 3D layers in `web/public/deep`. `web/tools/deep.py` made both from
the original downloads. You don't need to run it.

### What is real

Planet, Moon and Galilean moon positions, rotation, star positions and lunar relief are real. Cinematic scale compresses
sizes and distances. True scale does not. Nebulae and galaxies lie in their real
directions, but their positions, sizes, distances and depth are artistic in both scales. Other moon positions, close-approach orbit animations, warp and
the large engine flames are illustrative. All image and data credits are on the Credits page. NASA and ESA did not
make, review or endorse this project.

## Features

- **Real Orbital Physics**: Keplerian elements, J2 perturbations, atmospheric drag, solar radiation pressure
- **Quantum ML Models**: Variational quantum classifier with hybrid encoding + Quantum SVM
- **Classical Baselines**: SVM, Random Forest, Logistic Regression, MLP for comparison
- **Professional Visualizations**: 3D orbits, performance comparisons, kernel heatmaps
- **Hyperparameter Optimization**: Automated tuning with grid search
- **GPU Acceleration**: JIT compilation support
- **Publication Ready**: High-quality plots and comprehensive logging

## Installation

1. Clone or download the project files
2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Requirements
Tested with Python 3.13 and the exact versions in `requirements.txt`.

## Usage

### Basic Run
```bash
python main.py
```

### Quick Test Mode (smaller datasets)
```bash
python main.py --quick
```

### Demo data

The synthetic and sample CSV modes contain no real close approaches, so they now stop with
an explanation. `--legacy-noise-labels` restores the first demo's labels, which are random
GPS noise. Scores on them say nothing about collisions.

### Real data (ESA)

Download `Collision Avoidance Challenge - Dataset.zip` from
https://zenodo.org/records/4463683 and extract the CSV files into `data/esa/`.

```bash
python -m esa.sweep_quantum               # quantum variants, one change at a time
python -m esa.sweep_classical 36 8 auc    # same tuning budget for SVM, XGBoost and MLP
python -m esa.barren && python -m esa.curves
python -m esa.final_test                  # refuses to run twice: the test set is already open
```

Finished sweeps are logged in `results/`, so rerunning reuses them. See `results/RESULTS.md`.
On the test set the best quantum model ties the classical models and does not beat the simple
rule "the latest risk stays the same".

The second round looked for why alerts missed risky events and tried five improvements, choosing only by
cross-validation on training events. The quantum model improved on itself but still does not beat the rule.
See `results/ROUND2.md`, and `results/SUCCESS_RULE.md` for what was fixed in advance.

```bash
python -m esa.diagnose                    # why the first alerts missed events
python -m esa.round2                      # five improvements, one at a time, seeds 0 to 4
python -m esa.confirm                     # final recipes on ten new seeds
python -m esa.unused_test --open          # refuses to run twice: the unused events are already open
python -m esa.export_round2 && python -m esa.report2
```

A third round learned from failures in a loop and stopped after three changes without a real gain. See
`results/LOOP.md`. The model is unchanged.

Circuits are simulated exactly, not run on quantum hardware.

Data credit: European Space Agency, Collision Avoidance Challenge dataset, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### Tests
```bash
python -m pytest tests
```

## Project Structure

```
├── main.py                 # Main execution script
├── config.py              # Configuration parameters
├── physics.py             # Orbital mechanics simulation
├── quantum_model.py       # Quantum ML models (VQC + QSVM)
├── classical_models.py    # Classical ML baselines
├── visualization.py       # Plotting and visualization
├── requirements.txt       # Dependencies
└── outputs/               # Generated results and plots
    ├── quantum_satellite.png
    ├── orbit_3D.png
    ├── quantum_vs_classical.png
    ├── kernel_heatmap.png
    ├── best_weights.json
    └── hyperparams.json
```

## Physics Model

The system uses real orbital mechanics:

1. **Keplerian Elements**: Semi-major axis (a), eccentricity (e), inclination (i), RAAN, argument of perigee, true anomaly
2. **Coordinate Conversion**: Keplerian → Cartesian (x, y, z)
3. **Perturbations**:
   - J2 gravitational effects
   - Atmospheric drag (below 600km)
   - Solar radiation pressure
   - GPS measurement noise

## Quantum Circuit Architecture

### Hybrid Amplitude + Phase Encoding
```
Features → AmplitudeEmbedding + PhaseShift
```

### Variational Circuit
```
Layer 1: RY(θ) - RZ(φ) - RX(ψ) gates
Layer 2: CNOT entanglement
Layer 3: CZ + CRX additional entanglement
```

### Quantum SVM
Uses quantum kernel matrices for classical SVM classification.

## Output Files

- **quantum_satellite.png**: 4-panel comparison plot
- **orbit_3D.png**: 3D satellite orbits with Earth
- **quantum_vs_classical.png**: Performance comparison
- **kernel_heatmap.png**: Quantum kernel matrix
- **best_weights.json**: Trained quantum parameters
- **hyperparams.json**: Complete results and metadata

## Performance Metrics

The system provides:
- Accuracy, precision, recall, F1-score
- Training/inference time
- Memory usage
- Quantum circuit depth and parameter count

## Mathematical Background

### Amplitude Encoding
For input vector **x** = (x₁, x₂, ..., xₙ):
```
|ψ⟩ = Σᵢ xᵢ |i⟩  (normalized)
```

### Phase Encoding
```
U|ψ⟩ = Σᵢ e^(iφᵢ) xᵢ |i⟩
```

### Expectation Value Measurement
```
P(crash) = (1 - ⟨Z⟩)/2
```

## Citation

For academic use, please cite:
```
Quantum Satellite Collision Detection using Variational Quantum Circuits
- Hybrid amplitude-phase encoding
- Multi-layer entanglement
- Real orbital perturbations
```

## License

This project is provided as-is for educational and research purposes.
