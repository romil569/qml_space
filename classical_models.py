"""
Classical Machine Learning baselines for comparison
Implements SVM, Random Forest, Logistic Regression, and MLP
"""

import numpy as np
import time
import logging
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
import psutil
import os

logger = logging.getLogger(__name__)

class ClassicalBaselines:
    """Classical ML models for benchmarking against quantum models"""

    def __init__(self):
        self.models = {}
        self.results = {}
        self._initialize_models()

    def _initialize_models(self):
        """Initialize all classical models"""
        self.models = {
            'svm': SVC(kernel='rbf', C=1.0, random_state=42),
            'rf': RandomForestClassifier(n_estimators=100, random_state=42),
            'lr': LogisticRegression(random_state=42, max_iter=1000),
            'mlp': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42)
        }

    def train_all(self, X_train, y_train, X_test, y_test):
        """
        Train all classical models and evaluate performance

        Parameters:
        X_train, y_train: training data
        X_test, y_test: test data

        Returns:
        results dictionary with metrics
        """
        logger.info("Training and evaluating classical baselines")

        for name, model in self.models.items():
            logger.info(f"Training {name.upper()}...")

            # Measure training time and memory
            start_time = time.time()
            start_memory = psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024  # MB

            model.fit(X_train, y_train)

            train_time = time.time() - start_time
            end_memory = psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024  # MB
            memory_usage = end_memory - start_memory

            # Evaluate
            start_time = time.time()
            predictions = model.predict(X_test)
            inference_time = time.time() - start_time

            accuracy = accuracy_score(y_test, predictions)
            report = classification_report(y_test, predictions, output_dict=True)

            # Store results
            self.results[name] = {
                'accuracy': accuracy,
                'precision': report['weighted avg']['precision'],
                'recall': report['weighted avg']['recall'],
                'f1_score': report['weighted avg']['f1-score'],
                'train_time': train_time,
                'inference_time': inference_time,
                'memory_usage': memory_usage,
                'model': model
            }

            logger.info(f"{name.upper()} - Accuracy: {accuracy:.3f}, Train Time: {train_time:.3f}s")
        return self.results

    def get_comparison_table(self):
        """
        Generate comparison table for all models

        Returns:
        formatted table string
        """
        header = "| Model | Accuracy | Precision | Recall | F1-Score | Train Time (s) | Inference Time (s) | Memory (MB) |"
        separator = "|" + "|".join(["-" * (len(h.strip()) + 2) for h in header.split("|")[1:-1]]) + "|"

        rows = [header, separator]

        for name, metrics in self.results.items():
            row = (
                f"| {name.upper()} | "
                f"{metrics['accuracy']:.3f} | "
                f"{metrics['precision']:.3f} | "
                f"{metrics['recall']:.3f} | "
                f"{metrics['f1_score']:.3f} | "
                f"{metrics['train_time']:.3f} | "
                f"{metrics['inference_time']:.3f} | "
                f"{metrics['memory_usage']:.1f} |"
            )
            rows.append(row)

        return "\n".join(rows)

    def predict_all(self, X):
        """
        Get predictions from all trained models

        Parameters:
        X: input features

        Returns:
        dictionary of predictions
        """
        predictions = {}
        for name, model in self.models.items():
            predictions[name] = model.predict(X)
        return predictions

    def get_best_model(self):
        """
        Get the best performing model based on accuracy

        Returns:
        model name, accuracy
        """
        if not self.results:
            return None, 0

        best_model = max(self.results.items(), key=lambda x: x[1]['accuracy'])
        return best_model[0], best_model[1]['accuracy']

    def save_models(self, output_dir):
        """Save trained models (simplified - in practice use joblib or pickle)"""
        import pickle

        for name, result in self.results.items():
            model_path = os.path.join(output_dir, f'{name}_model.pkl')
            with open(model_path, 'wb') as f:
                pickle.dump(result['model'], f)

        logger.info(f"Classical models saved to {output_dir}")

    def get_model_info(self):
        """Get information about all models"""
        info = {}
        for name, result in self.results.items():
            info[name] = {
                'type': type(result['model']).__name__,
                'parameters': result['model'].get_params(),
                'accuracy': result['accuracy']
            }
        return info