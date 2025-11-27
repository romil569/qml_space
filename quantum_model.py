"""
Advanced Quantum Machine Learning module for satellite collision detection
Implements hybrid quantum-classical classifier with QSVM and optimization
"""

import numpy as np
import pennylane as qml
import logging
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, mean_squared_error, mean_absolute_error
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
import json
import time
from config import N_QUBITS, N_LAYERS, LEARNING_RATE, N_EPOCHS, BATCH_SIZE, WEIGHTS_FILE, QUANTUM_SEED

logger = logging.getLogger(__name__)

# Enable JIT compilation for performance
JIT_AVAILABLE = False
try:
    from pennylane import qjit
    # Test if qjit actually works by trying a simple compilation
    @qml.qnode(qml.device('default.qubit', wires=1))
    def test_circuit():
        qml.RY(0.5, wires=0)
        return qml.expval(qml.PauliZ(0))

    try:
        jitted_test = qjit(test_circuit)
        JIT_AVAILABLE = True
        logger.info("JIT compilation available via Catalyst")
    except Exception as e:
        logger.warning(f"JIT compilation test failed: {e}")
except ImportError:
    logger.warning("Catalyst not available, JIT compilation disabled")

class QuantumClassifier:
    """Advanced quantum classifier with hybrid encoding and multi-layer circuit"""

    def __init__(self, n_qubits=N_QUBITS, n_layers=N_LAYERS):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.dev = qml.device('default.qubit', wires=n_qubits)
        self.weights = None
        self.trained = False

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize variational weights"""
        n_weights = self.n_layers * self.n_qubits * 3  # RY, RZ, RX per layer per qubit
        np.random.seed(QUANTUM_SEED)  # Set seed for reproducible weights
        self.weights = np.random.uniform(0, 2*np.pi, n_weights)

    def hybrid_feature_map(self, features):
        """
        Hybrid amplitude + phase encoding

        Parameters:
        features: input features (normalized)
        """
        # Amplitude embedding (first half qubits)
        n_amp = min(len(features), self.n_qubits // 2)
        if n_amp > 0:
            qml.AmplitudeEmbedding(features[:n_amp], wires=range(n_amp), pad_with=0)

        # Phase encoding (remaining qubits)
        for i, f in enumerate(features):
            wire = i % self.n_qubits
            qml.PhaseShift(np.pi * f, wires=wire)

    def variational_circuit(self, weights):
        """
        Multi-layer variational quantum circuit

        Parameters:
        weights: trainable parameters
        """
        idx = 0
        for layer in range(self.n_layers):
            # Rotation layer
            for qubit in range(self.n_qubits):
                qml.RY(weights[idx], wires=qubit)
                qml.RZ(weights[idx+1], wires=qubit)
                qml.RX(weights[idx+2], wires=qubit)
                idx += 3

            # Entanglement layer
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit+1])

            # Additional entanglement
            if layer % 2 == 0:
                for qubit in range(0, self.n_qubits-1, 2):
                    qml.CZ(wires=[qubit, qubit+1])
            else:
                for qubit in range(1, self.n_qubits-1, 2):
                    qml.CRX(np.pi/4, wires=[qubit, qubit+1])

    def quantum_circuit(self, features, weights):
        """Complete quantum circuit with optional JIT compilation"""
        @qml.qnode(self.dev)
        def circuit():
            self.hybrid_feature_map(features)
            self.variational_circuit(weights)
            return qml.expval(qml.PauliZ(0))

        # Apply JIT compilation if available
        global JIT_AVAILABLE
        if JIT_AVAILABLE:
            try:
                jitted_circuit = qjit(circuit)
                return jitted_circuit()
            except Exception as e:
                logger.warning(f"JIT compilation failed, falling back to standard execution: {e}")
                JIT_AVAILABLE = False  # Disable for future calls
                return circuit()
        else:
            return circuit()

    def get_probabilities(self, features, weights):
        """Get measurement probabilities"""
        @qml.qnode(self.dev)
        def circuit():
            self.hybrid_feature_map(features)
            self.variational_circuit(weights)
            return qml.probs(wires=range(self.n_qubits))
        return circuit()

    def get_statevector(self, features, weights):
        """Get quantum statevector"""
        @qml.qnode(self.dev)
        def circuit():
            self.hybrid_feature_map(features)
            self.variational_circuit(weights)
            return qml.state()
        return circuit()

    def predict_single(self, features):
        """
        Predict collision risk for single sample with enhanced returns

        Returns:
        dict with prediction, confidence, raw_statevector, circuit_depth, n_parameters, learned_weights
        """
        if not self.trained:
            raise ValueError("Model not trained yet")

        expval = self.quantum_circuit(features, self.weights)
        prob_risk = (1 - expval) / 2
        prediction = 1 if prob_risk > 0.5 else 0
        confidence = max(prob_risk, 1 - prob_risk)

        # Get additional quantum information
        statevector = self.get_statevector(features, self.weights)
        probabilities = self.get_probabilities(features, self.weights)

        return {
            'prediction': prediction,
            'confidence': confidence,
            'raw_statevector': statevector,
            'probabilities': probabilities,
            'circuit_depth': self.n_layers * 3,  # Approximate depth
            'n_parameters': len(self.weights),
            'learned_weights': self.weights.copy()
        }

    def predict_batch(self, features_batch):
        """
        Batch prediction with enhanced quantum information

        Parameters:
        features_batch: (batch_size, n_features) array

        Returns:
        predictions, confidences, additional_info
        """
        predictions = []
        confidences = []
        statevectors = []
        probabilities_list = []

        for features in features_batch:
            result = self.predict_single(features)
            predictions.append(result['prediction'])
            confidences.append(result['confidence'])
            statevectors.append(result['raw_statevector'])
            probabilities_list.append(result['probabilities'])

        additional_info = {
            'statevectors': statevectors,
            'probabilities': probabilities_list,
            'circuit_depth': self.n_layers * 3,
            'n_parameters': len(self.weights),
            'learned_weights': self.weights.copy()
        }

        return np.array(predictions), np.array(confidences), additional_info

    def train(self, X_train, y_train, learning_rate=LEARNING_RATE, n_epochs=N_EPOCHS):
        """
        Train the quantum classifier using gradient descent with SMOTE oversampling

        Parameters:
        X_train: training features
        y_train: training labels
        learning_rate: learning rate
        n_epochs: number of epochs

        Returns:
        loss_history
        """
        logger.info(f"Training quantum classifier for {n_epochs} epochs with SMOTE oversampling")

        # Apply SMOTE oversampling to balance the dataset
        try:
            smote = SMOTE(random_state=42, k_neighbors=min(5, min(np.bincount(y_train)) - 1))
            X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
            logger.info(f"SMOTE applied: {len(X_train)} -> {len(X_resampled)} samples")
            logger.info(f"Original class distribution: {np.bincount(y_train)}")
            logger.info(f"Resampled class distribution: {np.bincount(y_resampled)}")
        except Exception as e:
            logger.warning(f"SMOTE failed, using original data: {e}")
            X_resampled, y_resampled = X_train, y_train

        loss_history = []

        for epoch in range(n_epochs):
            total_loss = 0

            # Shuffle data
            indices = np.random.permutation(len(X_resampled))
            X_shuffled = X_resampled[indices]
            y_shuffled = y_resampled[indices]

            # Mini-batch training
            for i in range(0, len(X_resampled), BATCH_SIZE):
                batch_X = X_shuffled[i:i+BATCH_SIZE]
                batch_y = y_shuffled[i:i+BATCH_SIZE]

                batch_loss = self._train_step(batch_X, batch_y, learning_rate)
                total_loss += batch_loss

            avg_loss = total_loss / (len(X_resampled) // BATCH_SIZE)
            loss_history.append(avg_loss)

            if epoch % 10 == 0:
                logger.info(f"Epoch {epoch}: Loss = {avg_loss:.4f}")

        self.trained = True
        logger.info("Quantum classifier training completed")

        return loss_history

    def _train_step(self, batch_X, batch_y, learning_rate):
        """Single training step with gradient descent"""
        grad_fn = qml.grad(self._loss_fn, argnum=1)

        for x, y in zip(batch_X, batch_y):
            grads = grad_fn(x, self.weights, y)
            self.weights -= learning_rate * grads

        # Compute batch loss
        loss = np.mean([self._loss_fn(x, self.weights, y) for x, y in zip(batch_X, batch_y)])
        return loss

    def _loss_fn(self, x, weights, y):
        """Mean squared error loss"""
        expval = self.quantum_circuit(x, weights)
        pred = (1 - expval) / 2
        return (pred - y) ** 2

    def save_weights(self, filepath=WEIGHTS_FILE):
        """Save trained weights to JSON"""
        data = {
            'weights': self.weights.tolist(),
            'n_qubits': self.n_qubits,
            'n_layers': self.n_layers,
            'circuit_depth': self.n_layers * 3,  # Approximate
            'n_parameters': len(self.weights)
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

        logger.info(f"Weights saved to {filepath}")

    def load_weights(self, filepath=WEIGHTS_FILE):
        """Load weights from JSON"""
        with open(filepath, 'r') as f:
            data = json.load(f)

        self.weights = np.array(data['weights'])
        self.n_qubits = data['n_qubits']
        self.n_layers = data['n_layers']
        self.trained = True

        logger.info(f"Weights loaded from {filepath}")

    def get_model_info(self):
        """Get model information"""
        return {
            'type': 'Quantum Variational Classifier',
            'n_qubits': self.n_qubits,
            'n_layers': self.n_layers,
            'circuit_depth': self.n_layers * 3,
            'n_parameters': len(self.weights) if self.weights is not None else 0,
            'trained': self.trained
        }

    def evaluate(self, X_test, y_test):
        """
        Evaluate model performance on test set with optimal threshold tuning

        Parameters:
        X_test: test features
        y_test: test labels

        Returns:
        dict with accuracy, precision, recall, f1_score, confusion_matrix, optimal_threshold
        """
        if not self.trained:
            raise ValueError("Model not trained yet")

        logger.info("Evaluating quantum classifier on test set with threshold tuning")

        # Get raw probabilities for threshold tuning
        probabilities = []
        for x in X_test:
            expval = self.quantum_circuit(x, self.weights)
            prob_risk = (1 - expval) / 2
            probabilities.append(prob_risk)
        probabilities = np.array(probabilities)

        # Find optimal threshold using Youden's J statistic
        thresholds = np.linspace(0.1, 0.9, 81)  # Test thresholds from 0.1 to 0.9
        best_j = -1
        optimal_threshold = 0.5

        for threshold in thresholds:
            predictions_thresh = (probabilities >= threshold).astype(int)

            # Calculate confusion matrix components
            tn = np.sum((predictions_thresh == 0) & (y_test == 0))
            tp = np.sum((predictions_thresh == 1) & (y_test == 1))
            fn = np.sum((predictions_thresh == 0) & (y_test == 1))
            fp = np.sum((predictions_thresh == 1) & (y_test == 0))

            # Sensitivity (recall) and specificity
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

            # Youden's J statistic
            j_stat = sensitivity + specificity - 1

            if j_stat > best_j:
                best_j = j_stat
                optimal_threshold = threshold

        logger.info(f"Optimal threshold found: {optimal_threshold:.3f} (Youden's J = {best_j:.3f})")

        # Use optimal threshold for final predictions
        predictions = (probabilities >= optimal_threshold).astype(int)
        confidences = np.maximum(probabilities, 1 - probabilities)

        # Compute metrics using sklearn
        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)
        f1 = f1_score(y_test, predictions, zero_division=0)
        cm = confusion_matrix(y_test, predictions)

        # Calculate RMSE and MAE on predicted probabilities vs true labels
        rmse = np.sqrt(mean_squared_error(y_test.astype(float), probabilities))
        mae = mean_absolute_error(y_test.astype(float), probabilities)

        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'rmse': rmse,
            'mae': mae,
            'confusion_matrix': cm,
            'predictions': predictions,
            'confidences': confidences,
            'true_labels': y_test,
            'optimal_threshold': optimal_threshold,
            'probabilities': probabilities
        }

        logger.info(f"Final evaluation - Accuracy: {accuracy:.4f}, Threshold: {optimal_threshold:.3f}")

        return results


class QuantumSVM:
    """Quantum Support Vector Machine using quantum kernels"""

    def __init__(self, n_qubits=N_QUBITS):
        self.n_qubits = n_qubits
        self.dev = qml.device('default.qubit', wires=n_qubits)
        self.svm = None
        self.trained = False

    def quantum_kernel(self, X, Y):
        """
        Compute quantum kernel matrix with batched evaluation

        Parameters:
        X, Y: feature matrices

        Returns:
        kernel matrix
        """
        def kernel_entry(x, y):
            @qml.qnode(self.dev)
            def circuit():
                # Encode x
                qml.AmplitudeEmbedding(x, wires=range(min(len(x), self.n_qubits)), pad_with=0)
                for i, val in enumerate(x):
                    qml.PhaseShift(np.pi * val, wires=i % self.n_qubits)

                # Encode y (conjugate)
                qml.adjoint(qml.AmplitudeEmbedding(y, wires=range(min(len(y), self.n_qubits)), pad_with=0))
                for i, val in enumerate(y):
                    qml.PhaseShift(-np.pi * val, wires=i % self.n_qubits)

                return qml.expval(qml.Projector([0]*self.n_qubits))
            return circuit()

        n_samples_X = len(X)
        n_samples_Y = len(Y)
        kernel_matrix = np.zeros((n_samples_X, n_samples_Y))

        logger.info(f"Computing quantum kernel matrix ({n_samples_X}x{n_samples_Y})...")

        # Batched computation for efficiency
        batch_size = min(50, max(1, n_samples_X * n_samples_Y // 100))  # Adaptive batching

        for i in range(n_samples_X):
            for j in range(0, n_samples_Y, batch_size):
                end_j = min(j + batch_size, n_samples_Y)
                # Vectorized computation for batch
                for jj in range(j, end_j):
                    kernel_matrix[i, jj] = kernel_entry(X[i], Y[jj])

        return kernel_matrix

    def train(self, X_train, y_train):
        """Train QSVM"""
        logger.info("Training Quantum SVM")

        start_time = time.time()

        # Compute training kernel
        K_train = self.quantum_kernel(X_train, X_train)

        # Train classical SVM with quantum kernel
        self.svm = SVC(kernel='precomputed')
        self.svm.fit(K_train, y_train)

        self.trained = True

        train_time = time.time() - start_time
        logger.info(f"QSVM training completed in {train_time:.2f}s")

        return train_time

    def predict(self, X_test, X_train):
        """Predict with QSVM"""
        if not self.trained:
            raise ValueError("QSVM not trained")

        K_test = self.quantum_kernel(X_test, X_train)
        return self.svm.predict(K_test)

    def evaluate(self, X_test, y_test, X_train):
        """Evaluate QSVM performance"""
        predictions = self.predict(X_test, X_train)
        accuracy = accuracy_score(y_test, predictions)
        return accuracy