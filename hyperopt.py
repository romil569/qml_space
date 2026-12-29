"""
Hyperparameter optimization module using Optuna
Optimizes quantum circuit parameters for satellite collision detection
"""

import optuna
import numpy as np
import logging
from quantum_model import QuantumClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score
import json
import time
from config import HYPERPARAMS_FILE

logger = logging.getLogger(__name__)

class QuantumHyperOptimizer:
    """Hyperparameter optimization for quantum satellite classifier"""

    def __init__(self, n_trials=50, timeout=3600):
        self.n_trials = n_trials
        self.timeout = timeout
        self.best_params = None
        self.best_score = 0
        self.study = None

    def objective(self, trial, X_train, y_train, X_val, y_val):
        """
        Optuna objective function for quantum classifier optimization

        Parameters:
        trial: Optuna trial object
        X_train, y_train: training data
        X_val, y_val: validation data

        Returns:
        validation PR-AUC (plain accuracy would reward always answering "safe")
        """
        # Suggest hyperparameters
        n_qubits = trial.suggest_int('n_qubits', 2, 8)
        n_layers = trial.suggest_int('n_layers', 1, 5)
        learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-1, log=True)
        n_epochs = trial.suggest_int('n_epochs', 20, 200)

        # Create quantum classifier with suggested parameters
        classifier = QuantumClassifier(n_qubits=n_qubits, n_layers=n_layers)

        # Train model
        try:
            loss_history = classifier.train(X_train, y_train,
                                          learning_rate=learning_rate,
                                          n_epochs=n_epochs)

            # Evaluate on validation set
            score = average_precision_score(y_val, classifier.predict_proba(X_val))

            # Log progress
            logger.info(f"Trial {trial.number}: PR-AUC = {score:.4f}, "
                       f"n_qubits={n_qubits}, n_layers={n_layers}, "
                       f"lr={learning_rate:.6f}, epochs={n_epochs}")

            return score

        except Exception as e:
            logger.warning(f"Trial {trial.number} failed: {str(e)}")
            return 0.0  # Return poor score for failed trials

    def optimize(self, X, y, test_size=0.2, random_state=42):
        """
        Run hyperparameter optimization

        Parameters:
        X, y: full dataset
        test_size: validation split size
        random_state: random seed

        Returns:
        best parameters and results
        """
        logger.info(f"Starting hyperparameter optimization with {self.n_trials} trials")

        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        # Create Optuna study
        self.study = optuna.create_study(direction='maximize',
                                        sampler=optuna.samplers.TPESampler(seed=random_state))

        # Run optimization
        start_time = time.time()
        self.study.optimize(lambda trial: self.objective(trial, X_train, y_train, X_val, y_val),
                           n_trials=self.n_trials, timeout=self.timeout)
        optimization_time = time.time() - start_time

        # Get best parameters
        self.best_params = self.study.best_params
        self.best_score = self.study.best_value

        logger.info(f"Optimization completed in {optimization_time:.2f}s")
        logger.info(f"Best validation PR-AUC: {self.best_score:.4f}")
        logger.info(f"Best parameters: {self.best_params}")

        # Train final model with best parameters
        best_classifier = QuantumClassifier(
            n_qubits=self.best_params['n_qubits'],
            n_layers=self.best_params['n_layers']
        )

        loss_history = best_classifier.train(
            X_train, y_train,
            learning_rate=self.best_params['learning_rate'],
            n_epochs=self.best_params['n_epochs']
        )

        # Evaluate on validation set
        predictions, _, quantum_info = best_classifier.predict_batch(X_val)
        final_score = average_precision_score(y_val, best_classifier.predict_proba(X_val))

        results = {
            'best_params': self.best_params,
            'best_pr_auc': self.best_score,
            'final_pr_auc': final_score,
            'optimization_time': optimization_time,
            'n_trials': len(self.study.trials),
            'training_curves': loss_history,
            'quantum_info': quantum_info,
            'study_trials': [
                {
                    'number': t.number,
                    'value': t.value,
                    'params': t.params,
                    'state': str(t.state)
                } for t in self.study.trials
            ]
        }

        return results, best_classifier

    def save_results(self, results, filepath=HYPERPARAMS_FILE):
        """Save optimization results to JSON"""
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = results.copy()
        if 'training_curves' in serializable_results:
            serializable_results['training_curves'] = [float(x) for x in results['training_curves']]
        if 'quantum_info' in serializable_results:
            qi = results['quantum_info'].copy()
            qi['learned_weights'] = qi['learned_weights'].tolist() if hasattr(qi['learned_weights'], 'tolist') else qi['learned_weights']
            if 'statevectors' in qi:
                qi['statevectors'] = [sv.tolist() if hasattr(sv, 'tolist') else sv for sv in qi['statevectors']]
            if 'probabilities' in qi:
                qi['probabilities'] = [p.tolist() if hasattr(p, 'tolist') else p for p in qi['probabilities']]
            serializable_results['quantum_info'] = qi

        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2, default=str)

        logger.info(f"Hyperparameter optimization results saved to {filepath}")

    def plot_optimization_history(self):
        """Plot optimization history (requires matplotlib)"""
        if self.study is None:
            logger.warning("No study available for plotting")
            return

        try:
            import matplotlib.pyplot as plt

            # Plot optimization history
            plt.figure(figsize=(12, 8))

            # Accuracy over trials
            plt.subplot(2, 2, 1)
            trials = [t.number for t in self.study.trials if t.value is not None]
            values = [t.value for t in self.study.trials if t.value is not None]
            plt.plot(trials, values, 'o-')
            plt.xlabel('Trial')
            plt.ylabel('PR-AUC')
            plt.title('Optimization History')

            # Parameter importance
            plt.subplot(2, 2, 2)
            try:
                optuna.visualization.matplotlib.plot_param_importances(self.study)
                plt.title('Parameter Importance')
            except:
                plt.text(0.5, 0.5, 'Parameter importance\nplot failed',
                        ha='center', va='center', transform=plt.gca().transAxes)

            # Parallel coordinate plot
            plt.subplot(2, 2, 3)
            try:
                optuna.visualization.matplotlib.plot_parallel_coordinate(self.study)
                plt.title('Parallel Coordinates')
            except:
                plt.text(0.5, 0.5, 'Parallel coordinate\nplot failed',
                        ha='center', va='center', transform=plt.gca().transAxes)

            # Contour plot (if 2D)
            plt.subplot(2, 2, 4)
            try:
                optuna.visualization.matplotlib.plot_contour(self.study)
                plt.title('Contour Plot')
            except:
                plt.text(0.5, 0.5, 'Contour plot failed\n(need 2+ parameters)',
                        ha='center', va='center', transform=plt.gca().transAxes)

            plt.tight_layout()
            plt.savefig('outputs/hyperopt_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()

            logger.info("Optimization plots saved to outputs/hyperopt_analysis.png")

        except ImportError:
            logger.warning("Matplotlib not available for plotting")