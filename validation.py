"""
Validation and error handling utilities for quantum satellite collision detection
"""

import numpy as np
import logging
from config import N_QUBITS, N_LAYERS, EARTH_RADIUS, COLLISION_THRESHOLD

logger = logging.getLogger(__name__)

class ValidationError(Exception):
    """Custom exception for validation errors"""
    pass

class DataValidator:
    """Data validation utilities"""

    @staticmethod
    def validate_positions(positions, name="positions"):
        """Validate position arrays"""
        if not isinstance(positions, np.ndarray):
            raise ValidationError(f"{name} must be a numpy array")

        if positions.ndim not in [2, 3]:
            raise ValidationError(f"{name} must be 2D or 3D array")

        if positions.shape[-1] != 3:
            raise ValidationError(f"{name} last dimension must be 3 (x,y,z)")

        if np.any(~np.isfinite(positions)):
            raise ValidationError(f"{name} contains non-finite values")

        # Check for reasonable position values (within 10 Earth radii)
        max_radius = 10 * EARTH_RADIUS
        radii = np.linalg.norm(positions.reshape(-1, 3), axis=1)
        if np.any(radii > max_radius):
            logger.warning(f"Some {name} are unusually far from Earth (>10R_earth)")

    @staticmethod
    def validate_labels(labels, n_samples=None):
        """Validate label arrays"""
        if not isinstance(labels, np.ndarray):
            raise ValidationError("Labels must be a numpy array")

        if labels.ndim != 1:
            raise ValidationError("Labels must be 1D array")

        if not np.all(np.isin(labels, [0, 1])):
            raise ValidationError("Labels must be binary (0 or 1)")

        if n_samples is not None and len(labels) != n_samples:
            raise ValidationError(f"Labels length ({len(labels)}) doesn't match n_samples ({n_samples})")

    @staticmethod
    def validate_features(features, n_features=None):
        """Validate feature arrays"""
        if not isinstance(features, np.ndarray):
            raise ValidationError("Features must be a numpy array")

        if features.ndim != 2:
            raise ValidationError("Features must be 2D array")

        if np.any(~np.isfinite(features)):
            raise ValidationError("Features contain non-finite values")

        if n_features is not None and features.shape[1] != n_features:
            raise ValidationError(f"Feature dimension ({features.shape[1]}) doesn't match expected ({n_features})")

    @staticmethod
    def validate_collision_threshold(threshold):
        """Validate collision threshold"""
        if not isinstance(threshold, (int, float)):
            raise ValidationError("Collision threshold must be numeric")

        if threshold <= 0:
            raise ValidationError("Collision threshold must be positive")

        if threshold > 10000:  # 10km
            logger.warning("Collision threshold is very large (>10km)")

class QuantumValidator:
    """Quantum model validation utilities"""

    @staticmethod
    def validate_quantum_params(n_qubits, n_layers):
        """Validate quantum circuit parameters"""
        if not isinstance(n_qubits, int) or n_qubits < 1:
            raise ValidationError("n_qubits must be a positive integer")

        if not isinstance(n_layers, int) or n_layers < 1:
            raise ValidationError("n_layers must be a positive integer")

        if n_qubits > 20:
            logger.warning("Large number of qubits may cause performance issues")

        if n_layers > 10:
            logger.warning("Large number of layers may cause training issues")

    @staticmethod
    def validate_weights(weights, n_qubits, n_layers):
        """Validate quantum weights"""
        expected_length = n_layers * n_qubits * 3  # RY, RZ, RX per layer per qubit

        if not isinstance(weights, np.ndarray):
            raise ValidationError("Weights must be a numpy array")

        if len(weights) != expected_length:
            raise ValidationError(f"Weights length ({len(weights)}) doesn't match expected ({expected_length})")

        if np.any(~np.isfinite(weights)):
            raise ValidationError("Weights contain non-finite values")

    @staticmethod
    def validate_circuit_depth(depth):
        """Validate circuit depth"""
        if not isinstance(depth, int) or depth < 1:
            raise ValidationError("Circuit depth must be a positive integer")

class TrainingValidator:
    """Training validation utilities"""

    @staticmethod
    def validate_hyperparameters(params):
        """Validate hyperparameter dictionary"""
        required_params = ['n_qubits', 'n_layers', 'learning_rate', 'n_epochs']

        for param in required_params:
            if param not in params:
                raise ValidationError(f"Missing required hyperparameter: {param}")

        QuantumValidator.validate_quantum_params(params['n_qubits'], params['n_layers'])

        if not isinstance(params['learning_rate'], (int, float)) or params['learning_rate'] <= 0:
            raise ValidationError("Learning rate must be positive")

        if not isinstance(params['n_epochs'], int) or params['n_epochs'] < 1:
            raise ValidationError("n_epochs must be a positive integer")

    @staticmethod
    def validate_loss_history(loss_history):
        """Validate loss history"""
        if not isinstance(loss_history, list):
            raise ValidationError("Loss history must be a list")

        if len(loss_history) == 0:
            raise ValidationError("Loss history is empty")

        if not all(isinstance(x, (int, float)) and np.isfinite(x) for x in loss_history):
            raise ValidationError("Loss history contains invalid values")

        if not all(x >= 0 for x in loss_history):
            logger.warning("Loss history contains negative values")

def safe_execute(func, *args, error_msg="Operation failed", **kwargs):
    """Safely execute a function with error handling"""
    try:
        return func(*args, **kwargs)
    except Exception as e:
        logger.error(f"{error_msg}: {str(e)}")
        raise

def validate_pipeline_inputs(positions_3d, labels, features_2d):
    """Validate all pipeline inputs"""
    try:
        DataValidator.validate_positions(positions_3d, "3D positions")
        DataValidator.validate_labels(labels)
        DataValidator.validate_features(features_2d, n_features=2)

        # Check that labels correspond to the number of time points
        if len(positions_3d.shape) == 3 and positions_3d.shape[1] != len(labels):
            raise ValidationError(f"Number of time points ({positions_3d.shape[1]}) doesn't match number of labels ({len(labels)})")

        logger.info("Pipeline input validation passed")
        return True

    except ValidationError as e:
        logger.error(f"Pipeline input validation failed: {str(e)}")
        return False

def log_system_info():
    """Log system and configuration information"""
    import sys
    import platform

    logger.info("System Information:")
    logger.info(f"  Python version: {sys.version}")
    logger.info(f"  Platform: {platform.platform()}")
    logger.info(f"  NumPy version: {np.__version__}")

    # Log configuration
    logger.info("Configuration:")
    logger.info(f"  Earth radius: {EARTH_RADIUS/1000:.0f} km")
    logger.info(f"  Collision threshold: {COLLISION_THRESHOLD} m")
    logger.info(f"  Default qubits: {N_QUBITS}")
    logger.info(f"  Default layers: {N_LAYERS}")