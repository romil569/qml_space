<<<<<<< HEAD
# Quantum Satellite Collision Detector

An advanced quantum machine learning system for detecting satellite collision risks using real orbital mechanics, variational quantum circuits, and quantum kernel methods.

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
- Python 3.8+
- PennyLane 0.38.0+
- NumPy 1.21+
- Matplotlib 3.5+
- Scikit-learn 1.0+
- Seaborn 0.11+

## Usage

### Basic Run
```bash
python main.py
```

### Quick Test Mode (smaller datasets)
```bash
python main.py --quick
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
=======
# qml_space
>>>>>>> 65ee1c2b6a3cb1b8b53a4d12b4468eb8e87f71b9
