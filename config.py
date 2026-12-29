"""
Configuration file for Quantum Satellite Collision Detector
"""

import os

# Project paths
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_DIR, 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Physics parameters
EARTH_RADIUS = 6371e3  # meters
EARTH_MU = 3.986004418e14  # m^3/s^2
EARTH_J2 = 1.08262668e-3
ATMOSPHERIC_DENSITY = 1e-12  # kg/m^3 at 600km
SOLAR_PRESSURE = 4.5e-6  # N/m^2

# Simulation parameters
N_SAMPLES = 1000
N_SATELLITES = 4
N_DEBRIS = 100
COLLISION_THRESHOLD = 1000  # meters
ALTITUDE_DRAG = 600e3  # meters
GPS_NOISE_STD = 10.0  # meters, GPS position measurement noise

# Quantum circuit parameters
N_QUBITS = 4
N_LAYERS = 3
LEARNING_RATE = 0.01
N_EPOCHS = 100
BATCH_SIZE = 32
HYPEROPT_TRIALS = int(os.environ.get('QML_HYPEROPT_TRIALS', 20))

# Classical models
CLASSICAL_MODELS = ['svm', 'rf', 'lr', 'mlp']

# Random seeds for reproducibility
RANDOM_SEED = 42
NUMPY_SEED = 42
QUANTUM_SEED = 42

# Visualization
FIG_SIZE = (12, 8)
DPI = 300

# Files
WEIGHTS_FILE = os.path.join(OUTPUT_DIR, 'best_weights.json')
HYPERPARAMS_FILE = os.path.join(OUTPUT_DIR, 'hyperparams.json')
QUANTUM_SATELLITE_PLOT = os.path.join(OUTPUT_DIR, 'quantum_satellite.png')
ORBIT_3D_PLOT = os.path.join(OUTPUT_DIR, 'orbit_3D.png')
QUANTUM_VS_CLASSICAL_PLOT = os.path.join(OUTPUT_DIR, 'quantum_vs_classical.png')
KERNEL_HEATMAP_PLOT = os.path.join(OUTPUT_DIR, 'kernel_heatmap.png')