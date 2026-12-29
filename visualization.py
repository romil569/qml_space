"""
Professional visualization module for quantum satellite collision detection
Creates publication-ready plots with high quality
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
import logging
import pandas as pd
import os
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix
from config import FIG_SIZE, DPI, QUANTUM_SATELLITE_PLOT, ORBIT_3D_PLOT, QUANTUM_VS_CLASSICAL_PLOT, KERNEL_HEATMAP_PLOT, OUTPUT_DIR

logger = logging.getLogger(__name__)

class SatelliteVisualizer:
    """Professional visualization tools for satellite collision detection"""

    def __init__(self, world_map=False):
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = FIG_SIZE
        plt.rcParams['savefig.dpi'] = DPI
        plt.rcParams['font.size'] = 12
        self.world_map = world_map

    def plot_3d_orbits(self, positions_3d, labels, debris_positions=None, save_path=ORBIT_3D_PLOT):
        """
        Create 3D orbit visualization with Earth sphere

        Parameters:
        positions_3d: (n_satellites, n_points, 3) array
        labels: collision risk labels
        debris_positions: (n_debris, 3) array
        """
        logger.info("Creating 3D orbit visualization")

        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')

        # Plot Earth
        earth_radius = 6371e3  # meters
        u = np.linspace(0, 2 * np.pi, 100)
        v = np.linspace(0, np.pi, 100)
        x = earth_radius * np.outer(np.cos(u), np.sin(v)) / 1e6  # Convert to Mm
        y = earth_radius * np.outer(np.sin(u), np.sin(v)) / 1e6
        z = earth_radius * np.outer(np.ones(np.size(u)), np.cos(v)) / 1e6
        ax.plot_surface(x, y, z, color='lightblue', alpha=0.3)

        # Plot satellite orbits
        colors = ['red' if label == 1 else 'green' for label in labels]
        for i, sat_pos in enumerate(positions_3d):
            sat_pos_km = sat_pos / 1e3  # Convert to km
            ax.scatter(sat_pos_km[:, 0], sat_pos_km[:, 1], sat_pos_km[:, 2],
                      c=colors, s=20, alpha=0.7, label=f'Satellite {i+1}')

        # Plot debris
        if debris_positions is not None:
            debris_km = debris_positions / 1e3
            ax.scatter(debris_km[:, 0], debris_km[:, 1], debris_km[:, 2],
                      c='black', s=5, alpha=0.5, label='Space Debris')

        ax.set_xlabel('X (km)')
        ax.set_ylabel('Y (km)')
        ax.set_zlabel('Z (km)')
        ax.set_title('3D Satellite Orbits with Collision Risks', fontsize=16, pad=20)
        ax.legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        plt.close()

        logger.info(f"3D orbit plot saved to {save_path}")

    def plot_2d_orbits_with_risks(self, positions_2d, labels, test_sample=None, save_path=None):
        """
        Create 2D orbit plot with collision risk highlights

        Parameters:
        positions_2d: (n_points, 2) array
        labels: collision risk labels
        test_sample: test point coordinates
        """
        fig, ax = plt.subplots(figsize=(12, 8))

        # Separate safe and risk points
        safe_points = positions_2d[labels == 0]
        risk_points = positions_2d[labels == 1]

        # Plot points
        ax.scatter(safe_points[:, 0], safe_points[:, 1], c='green', alpha=0.6,
                  s=30, label='Safe Orbits', edgecolors='darkgreen')
        ax.scatter(risk_points[:, 0], risk_points[:, 1], c='red', alpha=0.8,
                  s=50, label='Collision Risk', marker='x', linewidths=2)

        # Plot test sample
        if test_sample is not None:
            ax.scatter(test_sample[0], test_sample[1], c='blue', s=200,
                      marker='*', label='Test Point', edgecolors='black', linewidths=2)

        ax.set_xlabel('X Position (normalized)')
        ax.set_ylabel('Y Position (normalized)')
        ax.set_title('2D Satellite Orbits with Collision Risk Detection', fontsize=16)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        plt.close()

    def plot_quantum_probabilities(self, probabilities, save_path=None):
        """
        Plot quantum state probability histogram

        Parameters:
        probabilities: probability array
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        n_states = len(probabilities)
        states = [f'|{format(i, "0" + str(int(np.log2(n_states))) + "b")}>'
                 for i in range(n_states)]

        bars = ax.bar(states, probabilities, color='skyblue', alpha=0.7, edgecolor='navy')
        ax.set_xlabel('Quantum States')
        ax.set_ylabel('Probability')
        ax.set_title('Quantum State Probabilities', fontsize=16)
        ax.tick_params(axis='x', rotation=45)

        # Add value labels on bars
        for bar, prob in zip(bars, probabilities):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.3f}', ha='center', va='bottom')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        plt.close()

    def plot_quantum_vs_classical_comparison(self, quantum_results, classical_results, save_path=QUANTUM_VS_CLASSICAL_PLOT):
        """
        Create comprehensive comparison plot

        Parameters:
        quantum_results: dict with quantum metrics
        classical_results: dict with classical metrics
        """
        logger.info("Creating quantum vs classical comparison plot")

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

        # Prepare data
        models = ['Quantum'] + list(classical_results.keys())
        accuracies = [quantum_results.get('accuracy', 0)] + [r['accuracy'] for r in classical_results.values()]
        train_times = [quantum_results.get('train_time', 0)] + [r['train_time'] for r in classical_results.values()]
        inference_times = [quantum_results.get('inference_time', 0)] + [r['inference_time'] for r in classical_results.values()]
        memory_usage = [quantum_results.get('memory_usage', 0)] + [r['memory_usage'] for r in classical_results.values()]

        # Accuracy comparison
        bars1 = ax1.bar(models, accuracies, color=['purple'] + ['lightcoral']*len(classical_results))
        ax1.set_title('Model Accuracy Comparison', fontsize=14)
        ax1.set_ylabel('Accuracy')
        ax1.tick_params(axis='x', rotation=45)

        # Training time comparison
        bars2 = ax2.bar(models, train_times, color=['purple'] + ['lightgreen']*len(classical_results))
        ax2.set_title('Training Time Comparison', fontsize=14)
        ax2.set_ylabel('Time (seconds)')
        ax2.set_yscale('log')
        ax2.tick_params(axis='x', rotation=45)

        # Inference time comparison
        bars3 = ax3.bar(models, inference_times, color=['purple'] + ['lightblue']*len(classical_results))
        ax3.set_title('Inference Time Comparison', fontsize=14)
        ax3.set_ylabel('Time (seconds)')
        ax3.tick_params(axis='x', rotation=45)

        # Memory usage comparison
        bars4 = ax4.bar(models, memory_usage, color=['purple'] + ['orange']*len(classical_results))
        ax4.set_title('Memory Usage Comparison', fontsize=14)
        ax4.set_ylabel('Memory (MB)')
        ax4.tick_params(axis='x', rotation=45)

        # Add value labels
        for ax, bars in zip([ax1, ax2, ax3, ax4], [bars1, bars2, bars3, bars4]):
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + max(height*0.02, 0.01),
                       f'{height:.3f}', ha='center', va='bottom', fontsize=10)

        plt.suptitle('Quantum vs Classical Machine Learning Comparison', fontsize=16, y=0.98)
        plt.tight_layout()
        plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        plt.close()

        logger.info(f"Comparison plot saved to {save_path}")

    def plot_kernel_heatmap(self, kernel_matrix, save_path=KERNEL_HEATMAP_PLOT):
        """
        Plot quantum kernel matrix heatmap

        Parameters:
        kernel_matrix: (n_samples, n_samples) kernel matrix
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        im = ax.imshow(kernel_matrix, cmap='viridis', aspect='auto')
        ax.set_title('Quantum Kernel Matrix Heatmap', fontsize=16)
        ax.set_xlabel('Sample Index')
        ax.set_ylabel('Sample Index')

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Kernel Value')

        plt.tight_layout()
        plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        plt.close()

        logger.info(f"Kernel heatmap saved to {save_path}")

    def plot_decision_boundary(self, X, y, models, save_path=None):
        """
        Plot decision boundaries for different models

        Parameters:
        X: feature matrix
        y: labels
        models: dict of trained models
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()

        # Create meshgrid
        x_min, x_max = X[:, 0].min() - 0.1, X[:, 0].max() + 0.1
        y_min, y_max = X[:, 1].min() - 0.1, X[:, 1].max() + 0.1
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                           np.linspace(y_min, y_max, 100))

        model_names = ['Quantum'] + list(models.keys())
        plot_models = [None] + list(models.values())  # Placeholder for quantum

        for i, (name, model) in enumerate(zip(model_names, plot_models)):
            ax = axes[i]

            if name == 'Quantum':
                # For quantum, just plot the data points
                scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', alpha=0.7, edgecolors='k')
                ax.set_title('Quantum Decision Boundary\n(Data Points Only)', fontsize=14)
            else:
                # Plot decision boundary for classical models
                Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
                Z = Z.reshape(xx.shape)

                ax.contourf(xx, yy, Z, alpha=0.3, cmap='RdYlBu')
                scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', alpha=0.7, edgecolors='k')

            ax.set_xlabel('Feature 1')
            ax.set_ylabel('Feature 2')
            ax.set_title(f'{name} Decision Boundary', fontsize=14)

        # Remove empty subplots if any
        for i in range(len(model_names), len(axes)):
            fig.delaxes(axes[i])

        plt.suptitle('Decision Boundaries: Quantum vs Classical Models', fontsize=16, y=0.98)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        plt.close()

    def create_summary_plots(self, positions_2d, labels, quantum_results, classical_results,
                           kernel_matrix=None, test_sample=None):
        """
        Create all summary plots for the blog

        Parameters:
        positions_2d: 2D orbit positions
        labels: collision labels
        quantum_results: quantum model results
        classical_results: classical model results
        kernel_matrix: quantum kernel matrix
        test_sample: test point
        """
        logger.info("Creating all summary plots")

        # 3D orbits (placeholder - would need 3D data)
        # self.plot_3d_orbits(...)

        # 2D orbits with risks
        self.plot_2d_orbits_with_risks(positions_2d, labels, test_sample)

        # Quantum vs Classical comparison
        self.plot_quantum_vs_classical_comparison(quantum_results, classical_results)

        # Kernel heatmap
        if kernel_matrix is not None:
            self.plot_kernel_heatmap(kernel_matrix)

        # Decision boundaries
        # self.plot_decision_boundary(positions_2d, labels, classical_results)

        logger.info("All plots created successfully")

    def plot_2d_projection_from_csv(self, csv_path, save_path=None):
        """
        Create 2D projection image showing all satellite paths from CSV

        Parameters:
        csv_path: path to the CSV file
        save_path: path to save the plot
        """
        logger.info(f"Creating 2D projection from CSV: {csv_path}")

        # Read CSV
        df = pd.read_csv(csv_path)

        fig, ax = plt.subplots(figsize=(12, 8))

        # Plot all satellite positions
        safe_points = df[df['collision_risk'] == 0]
        risk_points = df[df['collision_risk'] == 1]

        ax.scatter(safe_points['x'], safe_points['y'], c='green', alpha=0.6, s=30, label='Safe Orbits')
        ax.scatter(risk_points['x'], risk_points['y'], c='red', alpha=0.8, s=50, marker='x', label='Collision Risk')

        ax.set_xlabel('X Position (m)')
        ax.set_ylabel('Y Position (m)')
        ax.set_title('2D Satellite Paths from Kaggle Dataset', fontsize=16)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
            logger.info(f"2D projection plot saved to {save_path}")
        plt.close()

    def plot_collision_risk_heatmap(self, positions_2d, labels, save_path=None):
        """
        Create heatmap showing collision-risk density

        Parameters:
        positions_2d: 2D positions array
        labels: collision risk labels
        save_path: path to save the plot
        """
        logger.info("Creating collision risk density heatmap")

        fig, ax = plt.subplots(figsize=(10, 8))

        # Create 2D histogram
        risk_points = positions_2d[labels == 1]
        x_bins = np.linspace(positions_2d[:, 0].min(), positions_2d[:, 0].max(), 50)
        y_bins = np.linspace(positions_2d[:, 1].min(), positions_2d[:, 1].max(), 50)

        hist, xedges, yedges = np.histogram2d(risk_points[:, 0], risk_points[:, 1], bins=[x_bins, y_bins])

        im = ax.imshow(hist.T, origin='lower', extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                      cmap='Reds', aspect='auto')
        ax.set_title('Collision Risk Density Heatmap', fontsize=16)
        ax.set_xlabel('X Position')
        ax.set_ylabel('Y Position')

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Risk Density')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
            logger.info(f"Collision risk heatmap saved to {save_path}")
        plt.close()

    def plot_confusion_matrix(self, y_true, y_pred, save_path=None):
        """
        Create confusion matrix plot

        Parameters:
        y_true: true labels
        y_pred: predicted labels
        save_path: path to save the plot
        """
        logger.info("Creating confusion matrix plot")

        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['Safe', 'Risk'], yticklabels=['Safe', 'Risk'])
        ax.set_title('Confusion Matrix', fontsize=16)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        plt.close()

    def create_kaggle_visualizations(self, csv_path, positions_3d, labels, debris_positions, y_true, y_pred, output_dir):
        """
        Create all required visualizations for Kaggle dataset

        Parameters:
        csv_path: path to Kaggle CSV
        positions_3d: 3D satellite positions
        labels: collision risk labels
        debris_positions: debris positions
        y_true: true labels for confusion matrix
        y_pred: predicted labels for confusion matrix
        output_dir: directory to save plots
        """
        logger.info("Creating Kaggle dataset visualizations")

        # Create timestamped output folder
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        viz_dir = os.path.join(output_dir, f"visualizations_{timestamp}")
        os.makedirs(viz_dir, exist_ok=True)

        # 3D orbit visualization
        orbit_3d_path = os.path.join(viz_dir, "3d_orbit_visualization.png")
        self.plot_3d_orbits(positions_3d, labels, debris_positions, save_path=orbit_3d_path)

        # 2D projection from CSV
        projection_2d_path = os.path.join(viz_dir, "2d_projection_csv.png")
        self.plot_2d_projection_from_csv(csv_path, save_path=projection_2d_path)

        # Collision risk heatmap
        heatmap_path = os.path.join(viz_dir, "collision_risk_heatmap.png")
        positions_2d = positions_3d[0] if len(positions_3d[0].shape) == 2 else positions_3d  # Assume first satellite
        if len(positions_2d.shape) == 2:
            positions_2d = positions_2d[:, :2]  # Take x,y
        self.plot_collision_risk_heatmap(positions_2d, labels, save_path=heatmap_path)

        # Confusion matrix
        cm_path = os.path.join(viz_dir, "confusion_matrix.png")
        self.plot_confusion_matrix(y_true, y_pred, save_path=cm_path)

        logger.info(f"All visualizations saved to {viz_dir}")
        return viz_dir

    def create_final_visualization(self, positions_3d, labels, debris_positions, csv_path=None, save_path=None, metrics=None):
        """
        Create a comprehensive final visualization image

        Parameters:
        positions_3d: 3D satellite positions
        labels: collision risk labels
        debris_positions: debris positions
        csv_path: optional CSV path for additional data
        save_path: path to save the final visualization
        """
        logger.info("Creating final comprehensive visualization")

        if save_path is None:
            save_path = os.path.join(OUTPUT_DIR, "output_visualization.png")

        fig = plt.figure(figsize=(16, 12))

        # Create subplot grid
        gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

        # 1. 3D Orbit Visualization (top-left, spans 2 columns)
        ax_3d = fig.add_subplot(gs[0, :2], projection='3d')

        # Plot Earth sphere if world map is enabled
        if self.world_map:
            earth_radius = 6371e3  # meters
            u = np.linspace(0, 2 * np.pi, 50)
            v = np.linspace(0, np.pi, 50)
            x = earth_radius * np.outer(np.cos(u), np.sin(v)) / 1e6  # Convert to Mm
            y = earth_radius * np.outer(np.sin(u), np.sin(v)) / 1e6
            z = earth_radius * np.outer(np.ones(np.size(u)), np.cos(v)) / 1e6
            ax_3d.plot_surface(x, y, z, color='lightblue', alpha=0.2, linewidth=0)

        # Plot satellite orbits
        colors = ['red' if label == 1 else 'green' for label in labels]
        for i, sat_pos in enumerate(positions_3d):
            if len(sat_pos.shape) == 2:  # (n_points, 3)
                sat_pos_km = sat_pos / 1e3  # Convert to km
                ax_3d.scatter(sat_pos_km[:, 0], sat_pos_km[:, 1], sat_pos_km[:, 2],
                           c=colors, s=10, alpha=0.6, label=f'Satellite {i+1}' if i < 3 else None)

        # Plot debris
        if debris_positions is not None and len(debris_positions) > 0:
            debris_km = debris_positions / 1e3
            ax_3d.scatter(debris_km[:, 0], debris_km[:, 1], debris_km[:, 2],
                       c='black', s=3, alpha=0.4, label='Space Debris')

        ax_3d.set_xlabel('X (km)', fontsize=10)
        ax_3d.set_ylabel('Y (km)', fontsize=10)
        ax_3d.set_zlabel('Z (km)', fontsize=10)
        ax_3d.set_title('3D Satellite Orbits with Collision Risks', fontsize=14, pad=20)
        if len(positions_3d) <= 3:  # Only show legend if few satellites
            ax_3d.legend(fontsize=8)

        # 2. 2D Projection (top-right)
        ax_2d = fig.add_subplot(gs[0, 2])

        # Get 2D positions
        positions_2d = positions_3d[0] if len(positions_3d[0].shape) == 2 else positions_3d
        if len(positions_2d.shape) == 2:
            positions_2d = positions_2d[:, :2]  # Take x,y

        safe_points = positions_2d[labels == 0]
        risk_points = positions_2d[labels == 1]

        ax_2d.scatter(safe_points[:, 0], safe_points[:, 1], c='green', alpha=0.6, s=20, label='Safe')
        ax_2d.scatter(risk_points[:, 0], risk_points[:, 1], c='red', alpha=0.8, s=30, marker='x', label='Risk')

        ax_2d.set_xlabel('X Position', fontsize=10)
        ax_2d.set_ylabel('Y Position', fontsize=10)
        ax_2d.set_title('2D Orbit Projection', fontsize=12)
        ax_2d.legend(fontsize=8)
        ax_2d.grid(True, alpha=0.3)

        # 3. Collision Risk Heatmap (bottom-left)
        ax_heat = fig.add_subplot(gs[1, 0])

        if len(labels) > 0 and np.sum(labels) > 0:
            risk_points = positions_2d[labels == 1]
            x_bins = np.linspace(positions_2d[:, 0].min(), positions_2d[:, 0].max(), 30)
            y_bins = np.linspace(positions_2d[:, 1].min(), positions_2d[:, 1].max(), 30)

            hist, xedges, yedges = np.histogram2d(risk_points[:, 0], risk_points[:, 1], bins=[x_bins, y_bins])

            im = ax_heat.imshow(hist.T, origin='lower', extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                              cmap='Reds', aspect='auto')
            plt.colorbar(im, ax=ax_heat, shrink=0.8)
        else:
            ax_heat.text(0.5, 0.5, 'No collision risks detected', ha='center', va='center', transform=ax_heat.transAxes)

        ax_heat.set_xlabel('X Position', fontsize=10)
        ax_heat.set_ylabel('Y Position', fontsize=10)
        ax_heat.set_title('Collision Risk Heatmap', fontsize=12)

        # 4. Statistics Summary (bottom-center)
        ax_stats = fig.add_subplot(gs[1, 1])

        # Calculate statistics
        n_satellites = len(positions_3d)
        n_samples = len(labels)
        n_risks = np.sum(labels)
        risk_percentage = (n_risks / n_samples * 100) if n_samples > 0 else 0
        n_debris = len(debris_positions) if debris_positions is not None else 0

        stats_text = f"""
Total Satellites: {n_satellites}
Data Points: {n_samples:,}
Collision Risks: {n_risks:,} ({risk_percentage:.1f}%)
Space Debris: {n_debris}
"""

        ax_stats.text(0.1, 0.8, stats_text, fontsize=11, verticalalignment='top',
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.5))
        ax_stats.set_xlim(0, 1)
        ax_stats.set_ylim(0, 1)
        ax_stats.axis('off')
        ax_stats.set_title('Dataset Statistics', fontsize=12)

        # 5. Model Performance (bottom-right)
        ax_perf = fig.add_subplot(gs[1, 2])

        names = [('Accuracy', 'accuracy'), ('Precision', 'precision'), ('Recall', 'recall'),
                 ('F1-Score', 'f1_score'), ('RMSE', 'rmse'), ('MAE', 'mae')]
        if metrics:
            lines = [f"• {label}: {metrics[key]:.3f}" for label, key in names if key in metrics]
            perf_text = "Quantum model (test set):\n" + "\n".join(lines)
        else:
            perf_text = "No evaluation was run"

        ax_perf.text(0.1, 0.8, perf_text, fontsize=10, verticalalignment='top',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.5))
        ax_perf.set_xlim(0, 1)
        ax_perf.set_ylim(0, 1)
        ax_perf.axis('off')
        ax_perf.set_title('Model Performance', fontsize=12)

        # Main title
        fig.suptitle('Quantum Satellite Collision Detection - Final Visualization', fontsize=16, y=0.98)

        plt.tight_layout()
        plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        plt.close()

        logger.info(f"Final comprehensive visualization saved to {save_path}")
        return save_path