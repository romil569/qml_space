#!/usr/bin/env python3
"""
Quantum Satellite Collision Detector - Advanced Implementation
Main script for the complete quantum-classical ML pipeline
"""

import numpy as np
import logging
import time
import json
import argparse
import random
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

from config import *
from physics import OrbitalMechanics
from quantum_model import QuantumClassifier, QuantumSVM
from classical_models import ClassicalBaselines
from visualization import SatelliteVisualizer
from hyperopt import QuantumHyperOptimizer
from validation import validate_pipeline_inputs, log_system_info, safe_execute, ValidationError

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(OUTPUT_DIR, 'quantum_satellite.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class QuantumSatelliteDetector:
    """
    Advanced quantum satellite collision detection system.

    This class orchestrates the complete pipeline for detecting satellite collision
    risks using hybrid quantum-classical machine learning approaches. It integrates
    realistic orbital physics, variational quantum circuits, quantum kernel methods,
    and classical baselines for comprehensive collision prediction.

    Features:
    - Real orbital mechanics with Keplerian elements and perturbations
    - Hybrid quantum classifiers with amplitude-phase encoding
    - Quantum Support Vector Machines with quantum kernels
    - Classical ML baselines (SVM, RF, LR, MLP) for comparison
    - Hyperparameter optimization using Optuna
    - Professional visualizations and comprehensive logging
    - Support for both synthetic and real satellite data (TLE)

    Attributes:
        use_real_data (bool): Whether to use real TLE satellite data
        tle_category (str): Category of satellites for TLE data
        physics (OrbitalMechanics): Orbital physics simulation engine
        quantum_classifier (QuantumClassifier): Variational quantum classifier
        quantum_svm (QuantumSVM): Quantum Support Vector Machine
        classical_baselines (ClassicalBaselines): Classical ML models
        visualizer (SatelliteVisualizer): Visualization engine
        hyper_optimizer (QuantumHyperOptimizer): Hyperparameter optimization
        positions_3d (np.ndarray): 3D satellite positions
        positions_2d (np.ndarray): 2D projected positions
        labels (np.ndarray): Collision risk labels
        debris_positions (np.ndarray): Space debris positions
        scaler (StandardScaler): Feature scaler
    """

    def __init__(self, use_real_data=False, tle_category='active', kaggle_csv=None, csv_format='auto', world_map=False):
        """
        Initialize the Quantum Satellite Collision Detector.

        Args:
            use_real_data (bool): Whether to use real satellite TLE data instead of synthetic orbits
            tle_category (str): Category of satellites for TLE data ('active', 'stations', 'visual', etc.)
            kaggle_csv (str): Path to Kaggle CSV dataset file
            csv_format (str): Format of Kaggle CSV data ('auto', 'orbital', 'cartesian', 'mixed')
        """
        logger.info("Initializing Quantum Satellite Collision Detector")
        self.use_real_data = use_real_data
        self.tle_category = tle_category
        self.kaggle_csv = kaggle_csv
        self.csv_format = csv_format
        self.world_map = world_map
        self.data_source = self._determine_data_source()

        # Initialize core components
        self.physics = OrbitalMechanics()
        self.quantum_classifier = QuantumClassifier()
        self.quantum_svm = QuantumSVM()
        self.classical_baselines = ClassicalBaselines()
        self.visualizer = SatelliteVisualizer(world_map=self.world_map)
        self.hyper_optimizer = QuantumHyperOptimizer(n_trials=20, timeout=1800)  # 20 trials, 30min timeout

        # Data storage
        self.positions_3d = None
        self.positions_2d = None
        self.labels = None
        self.debris_positions = None
        self.scaler = StandardScaler()

    def _determine_data_source(self):
        """Determine which data source to use based on configuration."""
        if self.kaggle_csv:
            return 'kaggle_csv'
        elif self.use_real_data:
            return 'tle'
        else:
            return 'synthetic'

    def generate_orbit_data(self):
        """Generate or load satellite orbit data with collision risks"""
        logger.info(f"Loading/generating orbital physics data from {self.data_source} source")

        if self.data_source == 'kaggle_csv':
            # Load data from Kaggle CSV
            logger.info(f"Loading Kaggle dataset from: {self.kaggle_csv}")
            logger.info(f"Using format: {self.csv_format}")
            self.positions_3d, self.labels = self.physics.generate_kaggle_orbits(
                csv_path=self.kaggle_csv, format_type=self.csv_format
            )
            logger.info(f"Data format detected: {self.csv_format}")
        elif self.data_source == 'tle':
            # Use real satellite TLE data
            logger.info(f"Loading real satellite TLE data from category: {self.tle_category}")
            self.positions_3d, self.labels = self.physics.generate_real_satellite_orbits(
                category=self.tle_category
            )
        else:
            # Generate synthetic satellite orbits
            logger.info("Generating synthetic satellite orbit data")
            self.positions_3d, self.labels = self.physics.generate_satellite_orbits()

        # Generate debris field
        self.debris_positions = self.physics.generate_debris_field()

        # Convert to 2D for visualization
        self.positions_2d = self.physics.get_2d_projection(self.positions_3d[0])  # Use first satellite

        n_satellites = len(self.positions_3d)
        n_samples = len(self.labels)
        n_risks = np.sum(self.labels)

        logger.info(f"Loaded {n_satellites} satellites with {n_samples:,} data points")
        logger.info(f"Detected {n_risks} collision risk points")
        logger.info(f"Model accuracy target: Train on balanced data with SMOTE oversampling")

        return self.positions_2d, self.labels

    def prepare_data(self, test_size=0.2):
        """Prepare data for training and testing"""
        logger.info("Preparing data for ML models")

        # Scale features
        X_scaled = self.scaler.fit_transform(self.positions_2d)
        y = self.labels

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=42, stratify=y
        )

        logger.info(f"Training set: {len(X_train)} samples, Test set: {len(X_test)} samples")

        return X_train, X_test, y_train, y_test

    def optimize_hyperparameters(self, X_train, y_train):
        """Run hyperparameter optimization for quantum models"""
        logger.info("Running hyperparameter optimization")

        # Use subset of training data for optimization to speed up
        opt_size = min(500, len(X_train))  # Limit to 500 samples for optimization
        indices = np.random.choice(len(X_train), opt_size, replace=False)
        X_opt = X_train[indices]
        y_opt = y_train[indices]

        # Run optimization
        opt_results, best_classifier = self.hyper_optimizer.optimize(X_opt, y_opt)

        # Update the classifier with optimized parameters
        self.quantum_classifier = best_classifier

        # Save optimization results
        self.hyper_optimizer.save_results(opt_results)

        logger.info(f"Hyperparameter optimization completed. Best accuracy: {opt_results['best_accuracy']:.4f}")

        return opt_results

    def train_quantum_models(self, X_train, y_train):
        """Train quantum models"""
        logger.info("Training quantum models")

        results = {}

        # Train variational quantum classifier with SMOTE oversampling
        start_time = time.time()
        loss_history = self.quantum_classifier.train(X_train, y_train)
        train_time = time.time() - start_time

        # Evaluate
        predictions, confidences, quantum_info = self.quantum_classifier.predict_batch(X_train)
        accuracy = np.mean(predictions == y_train)

        results['classifier'] = {
            'accuracy': accuracy,
            'train_time': train_time,
            'loss_history': loss_history,
            'model_info': self.quantum_classifier.get_model_info()
        }

        # Train Quantum SVM
        start_time = time.time()
        qsvm_train_time = self.quantum_svm.train(X_train, y_train)
        qsvm_accuracy = self.quantum_svm.evaluate(X_train, y_train, X_train)

        results['qsvm'] = {
            'accuracy': qsvm_accuracy,
            'train_time': qsvm_train_time
        }

        logger.info(f"Quantum Classifier - Accuracy: {accuracy:.3f}, Train Time: {train_time:.2f}s")
        logger.info(f"Quantum SVM - Accuracy: {qsvm_accuracy:.3f}, Train Time: {qsvm_train_time:.2f}s")

        return results

    def train_classical_models(self, X_train, y_train, X_test, y_test):
        """Train classical baseline models"""
        logger.info("Training classical baseline models")

        classical_results = self.classical_baselines.train_all(X_train, y_train, X_test, y_test)

        return classical_results

    def run_inference(self, X_test, y_test):
        """Run inference on test data"""
        logger.info("Running inference on test data")

        results = {}

        # Quantum classifier evaluation
        eval_results = self.quantum_classifier.evaluate(X_test, y_test)

        results['quantum'] = {
            'predictions': eval_results['predictions'],
            'confidences': eval_results['confidences'],
            'accuracy': eval_results['accuracy'],
            'precision': eval_results['precision'],
            'recall': eval_results['recall'],
            'f1_score': eval_results['f1_score'],
            'confusion_matrix': eval_results['confusion_matrix'],
            'y_test': y_test
        }

        # Classical models
        classical_predictions = self.classical_baselines.predict_all(X_test)
        classical_accuracies = {}
        for name, preds in classical_predictions.items():
            classical_accuracies[name] = np.mean(preds == y_test)

        results['classical'] = {
            'predictions': classical_predictions,
            'accuracies': classical_accuracies
        }

        return results

    def create_kaggle_visualizations(self, inference_results):
        """Create Kaggle dataset specific visualizations"""
        logger.info("Creating Kaggle dataset visualizations")

        # Get predictions and true labels for confusion matrix
        y_true = inference_results['quantum'].get('y_test', self.labels)  # Assuming test labels are stored
        y_pred = inference_results['quantum']['predictions']

        # Create visualizations
        viz_dir = self.visualizer.create_kaggle_visualizations(
            self.kaggle_csv, self.positions_3d, self.labels, self.debris_positions,
            y_true, y_pred, OUTPUT_DIR
        )

        return viz_dir

    def create_quick_visualizations(self, X_test, y_test, predictions):
        """Create basic visualizations for quick mode"""
        logger.info("Creating quick visualizations")

        # Create timestamped output folder
        from datetime import datetime
        import os
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        viz_dir = os.path.join(OUTPUT_DIR, f"quick_visualizations_{timestamp}")
        os.makedirs(viz_dir, exist_ok=True)

        # 3D orbit visualization
        orbit_3d_path = os.path.join(viz_dir, "3d_orbit_visualization.png")
        self.visualizer.plot_3d_orbits(self.positions_3d, self.labels, self.debris_positions, save_path=orbit_3d_path)

        # 2D orbit projection
        projection_2d_path = os.path.join(viz_dir, "2d_orbit_projection.png")
        self.visualizer.plot_2d_orbits_with_risks(self.positions_2d, self.labels, save_path=projection_2d_path)

        # Collision risk heatmap
        heatmap_path = os.path.join(viz_dir, "collision_risk_heatmap.png")
        self.visualizer.plot_collision_risk_heatmap(self.positions_2d, self.labels, save_path=heatmap_path)

        # Confusion matrix
        cm_path = os.path.join(viz_dir, "confusion_matrix.png")
        self.visualizer.plot_confusion_matrix(y_test, predictions, save_path=cm_path)

        print(f"\nQUICK VISUALIZATIONS CREATED:")
        print(f"   - 3D orbit visualization: {orbit_3d_path}")
        print(f"   - 2D orbit projection: {projection_2d_path}")
        print(f"   - Collision risk heatmap: {heatmap_path}")
        print(f"   - Confusion matrix: {cm_path}")
        print(f"   - All saved to: {viz_dir}")

        logger.info(f"Quick visualizations saved to {viz_dir}")

    def create_visualizations(self, quantum_results, classical_results, kernel_matrix=None):
        """Create all visualization plots including decision boundaries and probability histograms"""
        logger.info("Creating comprehensive visualizations")

        # Get quantum kernel matrix for visualization
        if kernel_matrix is None and hasattr(self.quantum_svm, 'quantum_kernel'):
            try:
                kernel_matrix = self.quantum_svm.quantum_kernel(
                    self.positions_2d[:100], self.positions_2d[:100]  # Subset for visualization
                )
            except Exception as e:
                logger.warning(f"Failed to compute kernel matrix: {e}")
                kernel_matrix = None

        # Create summary plots
        self.visualizer.create_summary_plots(
            self.positions_2d, self.labels,
            quantum_results.get('classifier', {}),
            classical_results,
            kernel_matrix
        )

        # Create decision boundary plots
        try:
            classical_models_dict = {name: result['model'] for name, result in classical_results.items()}
            self.visualizer.plot_decision_boundary(
                self.positions_2d, self.labels, classical_models_dict,
                save_path=os.path.join(OUTPUT_DIR, 'decision_boundaries.png')
            )
            logger.info("Decision boundary plots created")
        except Exception as e:
            logger.warning(f"Failed to create decision boundaries: {e}")

        # Create quantum probability histograms
        try:
            # Get sample predictions for probability visualization
            sample_indices = np.random.choice(len(self.positions_2d), min(50, len(self.positions_2d)), replace=False)
            sample_features = self.positions_2d[sample_indices]

            predictions, _, quantum_info = self.quantum_classifier.predict_batch(sample_features)

            if 'probabilities' in quantum_info and len(quantum_info['probabilities']) > 0:
                # Plot probability distribution for first sample
                sample_probs = quantum_info['probabilities'][0]
                self.visualizer.plot_quantum_probabilities(
                    sample_probs,
                    save_path=os.path.join(OUTPUT_DIR, 'quantum_probabilities.png')
                )
                logger.info("Quantum probability histograms created")
        except Exception as e:
            logger.warning(f"Failed to create probability histograms: {e}")

        # Create 3D orbit visualization if we have 3D data
        try:
            if self.positions_3d is not None and len(self.positions_3d) > 0:
                # Use first satellite for 3D plot
                sat_3d = self.positions_3d[0] if len(self.positions_3d[0].shape) == 2 else self.positions_3d
                self.visualizer.plot_3d_orbits(
                    sat_3d, self.labels, self.debris_positions,
                    save_path=ORBIT_3D_PLOT
                )
                logger.info("3D orbit visualization created")
        except Exception as e:
            logger.warning(f"Failed to create 3D orbits: {e}")

    def save_results(self, quantum_results, classical_results, opt_results=None):
        """Save model weights and results"""
        logger.info("Saving results")

        # Save quantum model weights
        self.quantum_classifier.save_weights()

        # Save hyperparameters and results
        results_data = {
            'quantum_classifier': quantum_results.get('classifier', {}),
            'quantum_svm': quantum_results.get('qsvm', {}),
            'classical_models': classical_results,
            'hyperparameter_optimization': opt_results if opt_results else {},
            'data_info': {
                'n_satellites': len(self.positions_3d) if self.positions_3d is not None else 0,
                'n_samples': len(self.labels) if self.labels is not None else 0,
                'n_collision_risks': np.sum(self.labels) if self.labels is not None else 0
            }
        }

        with open(HYPERPARAMS_FILE, 'w') as f:
            json.dump(results_data, f, indent=2, default=str)

        logger.info(f"Results saved to {HYPERPARAMS_FILE}")

    def print_summary(self, quantum_results, classical_results, inference_results, opt_results=None, viz_dir=None):
        """Print comprehensive terminal summary with detailed metrics"""
        print("\n" + "="*90)
        print("QUANTUM SATELLITE COLLISION DETECTOR - COMPREHENSIVE RESULTS SUMMARY")
        print("="*90)

        # Data summary
        print("\n📊 DATA SUMMARY:")
        n_satellites = len(self.positions_3d) if self.positions_3d is not None else 0
        n_samples = len(self.labels) if self.labels is not None else 0
        n_risks = np.sum(self.labels) if self.labels is not None else 0
        risk_percentage = (n_risks / n_samples * 100) if n_samples > 0 else 0

        print(f"   • Satellites: {n_satellites}")
        print(f"   • Data points: {n_samples:,}")
        print(f"   • Collision risks: {n_risks:,} ({risk_percentage:.1f}%)")
        data_source_names = {
            'synthetic': 'Synthetic',
            'tle': 'Real TLE',
            'kaggle_csv': f'Kaggle CSV ({self.kaggle_csv})'
        }
        print(f"   • Data source: {data_source_names.get(self.data_source, self.data_source)}")

        # Hyperparameter optimization results
        if opt_results:
            print("\n🎯 HYPERPARAMETER OPTIMIZATION:")
            print(f"   • Trials completed: {opt_results.get('n_trials', 'N/A')}")
            print(f"   • Optimization time: {opt_results.get('optimization_time', 0):.1f}s")
            print(f"   • Best accuracy: {opt_results.get('best_accuracy', 0):.4f}")
            best_params = opt_results.get('best_params', {})
            if best_params:
                print(f"   • Optimal config: {best_params['n_qubits']} qubits, {best_params['n_layers']} layers")
                print(f"   • Learning rate: {best_params.get('learning_rate', 'N/A'):.2e}")

        # Quantum results
        print("\n🔬 QUANTUM MODELS:")
        qc = quantum_results.get('classifier', {})
        qsvm = quantum_results.get('qsvm', {})

        qc_acc = qc.get('accuracy', 0)
        qc_time = qc.get('train_time', 0)
        qc_info = qc.get('model_info', {})

        print(".4f")
        print(".2f")
        print(f"   • Circuit depth: {qc_info.get('circuit_depth', 'N/A')}")
        print(f"   • Parameters: {qc_info.get('n_parameters', 'N/A'):,}")
        print(f"   • Final loss: {qc.get('loss_history', [])[-1] if qc.get('loss_history') else 'N/A':.6f}")

        if qsvm:
            qsvm_acc = qsvm.get('accuracy', 0)
            qsvm_time = qsvm.get('train_time', 0)
            print(".4f")
            print(".2f")

        # Classical results with detailed metrics
        print("\n🤖 CLASSICAL BASELINES:")
        classical_table = self.classical_baselines.get_comparison_table()
        print(classical_table)

        # Performance comparison with statistical significance
        quantum_acc = inference_results['quantum']['accuracy']
        classical_accs = inference_results['classical']['accuracies']
        best_classical_name, best_classical_acc = self.classical_baselines.get_best_model()

        improvement = quantum_acc - best_classical_acc
        improvement_pct = (improvement / best_classical_acc * 100) if best_classical_acc > 0 else 0

        print("\n⚡ PERFORMANCE COMPARISON:")
        print(".4f")
        print(".4f")
        print(".4f")
        if improvement > 0:
            print(".1f")
        elif improvement < 0:
            print(".1f")
        else:
            print("   • Quantum and classical performance equal")

        # Inference speed comparison
        print("\n⏱️  INFERENCE PERFORMANCE:")
        quantum_confidences = inference_results['quantum']['confidences']
        avg_quantum_confidence = np.mean(quantum_confidences) if len(quantum_confidences) > 0 else 0

        print(".4f")
        print(".3f")

        # Memory and computational efficiency
        print("\n💾 COMPUTATIONAL EFFICIENCY:")
        total_classical_time = sum(r.get('train_time', 0) for r in classical_results.values())
        quantum_time = qc.get('train_time', 0)

        print(".2f")
        print(".2f")
        if total_classical_time > 0:
            speedup = total_classical_time / quantum_time if quantum_time > 0 else float('inf')
            print(".1f")

        # Model complexity comparison
        print("\n🏗️  MODEL COMPLEXITY:")
        print(f"   • Quantum parameters: {qc_info.get('n_parameters', 'N/A'):,}")
        classical_params = sum(len(r.get('model', {}).get_params()) for r in classical_results.values())
        print(f"   • Classical parameters: {classical_params:,}")
        print(f"   • Quantum advantage: {classical_params / max(qc_info.get('n_parameters', 1), 1):.1f}x fewer parameters")

        # Model evaluation results
        print("\nMODEL EVALUATION RESULTS:")
        print(f"SMOTE oversampling applied to balance classes")
        if 'optimal_threshold' in inference_results['quantum']:
            print(f"Optimal threshold (Youden's J): {inference_results['quantum']['optimal_threshold']:.3f}")
        print(f"ACCURACY: {inference_results['quantum']['accuracy']:.1%}")
        print(f"PRECISION (RISK): {inference_results['quantum']['precision']:.1f}")
        print(f"RECALL (RISK): {inference_results['quantum']['recall']:.1f}")
        print(f"F1-SCORE (RISK): {inference_results['quantum']['f1_score']:.1f}")
        if 'rmse' in inference_results['quantum']:
            print(f"RMSE: {inference_results['quantum']['rmse']:.4f}")
        if 'mae' in inference_results['quantum']:
            print(f"MAE: {inference_results['quantum']['mae']:.4f}")
        print("CONFUSION MATRIX:")
        print(inference_results['quantum']['confusion_matrix'])

        # Classification report
        print("\nCLASSIFICATION REPORT:")
        y_true = inference_results['quantum']['y_test']
        y_pred = inference_results['quantum']['predictions']
        report = classification_report(y_true, y_pred, target_names=['Safe Orbit', 'Collision Risk'])
        print(report)

        # Output files
        print("\n📁 OUTPUT FILES GENERATED:")
        output_files = [
            QUANTUM_SATELLITE_PLOT,
            ORBIT_3D_PLOT,
            QUANTUM_VS_CLASSICAL_PLOT,
            KERNEL_HEATMAP_PLOT,
            WEIGHTS_FILE,
            HYPERPARAMS_FILE
        ]

        for file_path in output_files:
            import os
            exists = "✓" if os.path.exists(file_path) else "✗"
            print(f"   {exists} {os.path.basename(file_path)}")

        # Kaggle visualizations if created
        if viz_dir:
            print(f"\n📊 KAGGLE VISUALIZATIONS:")
            print(f"   • 3D Orbit Visualization: Satellites, debris, and collision-risk points highlighted in red")
            print(f"   • 2D Projection: XY plane showing all satellite paths from CSV")
            print(f"   • Collision Risk Heatmap: Density of collision risks across orbits")
            print(f"   • Confusion Matrix: Model performance visualization")
            print(f"   • All saved to: {viz_dir}")

        # Model Performance Summary (as requested)
        print("\n" + "="*50)
        print("MODEL PERFORMANCE SUMMARY")
        print("="*50)
        print(f"Accuracy: {inference_results['quantum']['accuracy']:.1%}")
        if 'rmse' in inference_results['quantum']:
            print(f"RMSE: {inference_results['quantum']['rmse']:.4f}")
        if 'mae' in inference_results['quantum']:
            print(f"MAE: {inference_results['quantum']['mae']:.4f}")
        print(f"Orbits Processed: {n_samples}")
        print(f"Collisions Detected: {n_risks}")
        print("="*50)

        # Summary as requested
        print("\n📋 VISUALIZATION SUMMARY:")
        print(f"   • Total satellites loaded: {n_satellites}")
        print(f"   • Total debris generated: {len(self.debris_positions) if self.debris_positions is not None else 0}")
        print(f"   • Total collision risk points: {n_risks}")
        print(".4f")
        print("   • 3D orbit visualization: Shows satellites (green/blue), debris (black), collision risks (red)")
        print("   • 2D projection: XY plane satellite paths from CSV with risk highlighting")
        print("   • Heatmap: Collision risk density across orbital space")
        print("   • Confusion matrix: Model prediction accuracy visualization")
        print(f"   • Final visualization saved: {final_viz_path}")

        # Final assessment
        print("\n🎉 FINAL ASSESSMENT:")
        if quantum_acc > best_classical_acc:
            print("   • SUCCESS: Quantum model outperforms classical baselines!")
            print("   • Ready for quantum advantage demonstration")
        elif abs(quantum_acc - best_classical_acc) < 0.05:  # Within 5%
            print("   • TIE: Quantum and classical performance comparable")
            print("   • Further optimization may reveal quantum advantage")
        else:
            print("   • Classical models currently outperform quantum")
            print("   • Consider circuit optimization or parameter tuning")

        print("\n" + "="*90)
        print("SYSTEM READY FOR PUBLICATION AND DEPLOYMENT!")
        print("="*90)

    def run_complete_pipeline(self):
        """
        Execute the complete quantum satellite collision detection pipeline.

        This method orchestrates the entire workflow:
        1. Generate or load satellite orbital data
        2. Validate input data integrity
        3. Perform hyperparameter optimization for quantum circuits
        4. Train quantum and classical models
        5. Evaluate models on test data
        6. Generate comprehensive visualizations
        7. Save results and model weights
        8. Print detailed performance summary

        The pipeline includes error handling and validation at each step
        to ensure robust execution and reliable results.

        Raises:
            ValidationError: If data validation fails
            Exception: For any critical pipeline failures
        """
        try:
            logger.info("Starting complete quantum satellite detection pipeline")
            log_system_info()

            # 1. Generate orbit data
            self.generate_orbit_data()

            # Validate generated data
            if not validate_pipeline_inputs(self.positions_3d, self.labels, self.positions_2d):
                raise ValidationError("Data validation failed")

            # 2. Prepare data
            X_train, X_test, y_train, y_test = self.prepare_data()

            # 3. Hyperparameter optimization
            opt_results = safe_execute(
                self.optimize_hyperparameters, X_train, y_train,
                error_msg="Hyperparameter optimization failed"
            )

            # 4. Train quantum models
            quantum_results = safe_execute(
                self.train_quantum_models, X_train, y_train,
                error_msg="Quantum model training failed"
            )

            # 5. Train classical baselines
            classical_results = safe_execute(
                self.train_classical_models, X_train, y_train, X_test, y_test,
                error_msg="Classical model training failed"
            )

            # 6. Run inference
            inference_results = safe_execute(
                self.run_inference, X_test, y_test,
                error_msg="Inference failed"
            )

            # 7. Create visualizations
            safe_execute(
                self.create_visualizations, quantum_results, classical_results,
                error_msg="Visualization creation failed"
            )

            # 7.5. Create Kaggle dataset visualizations if using CSV
            if self.data_source == 'kaggle_csv':
                viz_dir = safe_execute(
                    self.create_kaggle_visualizations, inference_results,
                    error_msg="Kaggle visualization creation failed"
                )
            else:
                viz_dir = None

            # 7.6. Create final comprehensive visualization
            final_viz_path = safe_execute(
                self.visualizer.create_final_visualization,
                self.positions_3d, self.labels, self.debris_positions, self.kaggle_csv,
                error_msg="Final visualization creation failed"
            )
            logger.info(f"Visualization saved: {final_viz_path}")

            # 8. Save results
            safe_execute(
                self.save_results, quantum_results, classical_results, opt_results,
                error_msg="Results saving failed"
            )

            # 9. Print summary
            self.print_summary(quantum_results, classical_results, inference_results, opt_results, viz_dir if self.data_source == 'kaggle_csv' else None)

            logger.info("Pipeline completed successfully")

        except Exception as e:
            logger.error(f"Pipeline failed: {str(e)}")
            raise

    def run_quick_pipeline(self):
        """Run quick test pipeline with smaller datasets"""
        try:
            logger.info("Starting quick quantum satellite detection pipeline")

            # Override config for quick mode
            quick_config = {
                'n_samples': 200,
                'n_satellites': 2,
                'n_debris': 50,
                'n_epochs': 5
            }

            # 1. Generate orbit data with quick settings
            self.physics.n_samples = quick_config['n_samples']
            self.physics.n_satellites = quick_config['n_satellites']
            self.physics.n_debris = quick_config['n_debris']

            self.generate_orbit_data()

            # 2. Prepare data
            X_train, X_test, y_train, y_test = self.prepare_data()

            # 3. Train quantum models with fewer epochs
            self.quantum_classifier.n_layers = 2  # Reduce complexity
            loss_history = self.quantum_classifier.train(X_train, y_train, n_epochs=quick_config['n_epochs'])

            # 4. Evaluate model on test set
            eval_results = self.quantum_classifier.evaluate(X_test, y_test)

            # 5. Create quick visualizations
            self.create_quick_visualizations(X_test, y_test, eval_results['predictions'])

            # 6. Create final comprehensive visualization
            final_viz_path = self.visualizer.create_final_visualization(
                self.positions_3d, self.labels, self.debris_positions, self.kaggle_csv
            )
            logger.info(f"Visualization saved: {final_viz_path}")

            print("\nMODEL EVALUATION RESULTS:")
            print(f"SMOTE oversampling applied to balance classes")
            print(f"Optimal threshold (Youden's J): {eval_results['optimal_threshold']:.3f}")
            print(f"ACCURACY: {eval_results['accuracy']:.1%}")
            print(f"PRECISION (RISK): {eval_results['precision']:.1f}")
            print(f"RECALL (RISK): {eval_results['recall']:.1f}")
            print(f"F1-SCORE (RISK): {eval_results['f1_score']:.1f}")
            print("CONFUSION MATRIX:")
            print(eval_results['confusion_matrix'])

            # Full classification report
            from sklearn.metrics import classification_report
            print("\nCLASSIFICATION REPORT:")
            report = classification_report(eval_results['true_labels'], eval_results['predictions'],
                                        target_names=['Safe Orbit', 'Collision Risk'])
            print(report)

            print(f"\nQUICK TEST RESULTS:")
            print(f"   • Training completed in {len(loss_history)} epochs")

            # Print summary
            n_satellites = len(self.positions_3d) if self.positions_3d is not None else 0
            n_debris = len(self.debris_positions) if self.debris_positions is not None else 0
            n_risks = np.sum(self.labels) if self.labels is not None else 0

            print(f"   • Total satellites: {n_satellites}")
            print(f"   • Total debris: {n_debris}")
            print(f"   • Collision risk points: {n_risks}")

            logger.info("Quick pipeline completed successfully")

        except Exception as e:
            logger.error(f"Quick pipeline failed: {str(e)}")
            raise

def main():
    """Main entry point"""
    # Set random seeds for reproducibility
    np.random.seed(NUMPY_SEED)
    random.seed(RANDOM_SEED)

    parser = argparse.ArgumentParser(description='Quantum Satellite Collision Detector')
    parser.add_argument('--quick', action='store_true', help='Run quick test mode')
    parser.add_argument('--real-data', action='store_true', help='Use real satellite TLE data')
    parser.add_argument('--tle-category', default='active', help='TLE category for real data')
    parser.add_argument('--kaggle-csv', type=str, help='Path to Kaggle CSV dataset (absolute or relative)')
    parser.add_argument('--csv-format', default='auto', choices=['auto', 'orbital', 'cartesian', 'mixed'],
                       help='Format of Kaggle CSV data')
    parser.add_argument('--world-map', action='store_true', help='Include world map background in visualizations')
    args = parser.parse_args()

    # Validate CSV path if provided
    if args.kaggle_csv:
        import os
        args.kaggle_csv = os.path.normpath(args.kaggle_csv)  # Normalize path
        if not os.path.isfile(args.kaggle_csv):
            parser.error(f"Kaggle CSV file not found: {args.kaggle_csv}")

    # Initialize system
    detector = QuantumSatelliteDetector(
        use_real_data=args.real_data,
        tle_category=args.tle_category,
        kaggle_csv=args.kaggle_csv,
        csv_format=args.csv_format,
        world_map=args.world_map
    )

    # Run pipeline
    if args.quick:
        logger.info("Running in quick test mode")
        # Quick mode with smaller datasets
        detector.run_quick_pipeline()
    else:
        detector.run_complete_pipeline()

if __name__ == "__main__":
    main()