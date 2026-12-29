"""
Orbital physics module for satellite collision detection
Implements real Keplerian orbital mechanics with perturbations and GPS noise
"""

import numpy as np
import logging
from typing import Tuple
from config import EARTH_RADIUS, EARTH_MU, EARTH_J2, ATMOSPHERIC_DENSITY, SOLAR_PRESSURE, N_SAMPLES, N_SATELLITES, N_DEBRIS, COLLISION_THRESHOLD, ALTITUDE_DRAG, GPS_NOISE_STD, NUMPY_SEED
from tle_data import TLEDataManager
from kaggle_data import KaggleDataLoader

logger = logging.getLogger(__name__)

class OrbitalMechanics:
    """Real orbital mechanics simulator with perturbations"""

    def __init__(self, legacy_noise_labels=False):
        # legacy_noise_labels reproduces the original demo, which flagged random GPS
        # noise in the orbit radius as "collision risk". It carries no real signal.
        self.legacy_noise_labels = legacy_noise_labels
        self.earth_radius = EARTH_RADIUS
        self.mu = EARTH_MU
        self.j2 = EARTH_J2
        self.rho_atm = ATMOSPHERIC_DENSITY
        self.p_solar = SOLAR_PRESSURE
        self.tle_manager = TLEDataManager()
        self.kaggle_loader = KaggleDataLoader()

        # Set seed for reproducible orbital generation
        np.random.seed(NUMPY_SEED)

    def keplerian_to_cartesian(self, a, e, i, raan, arg_p, nu):
        """
        Convert Keplerian elements to 3D Cartesian coordinates (vectorized)

        Parameters:
        a: semi-major axis (m) - scalar or array
        e: eccentricity - scalar or array
        i: inclination (rad) - scalar or array
        raan: right ascension of ascending node (rad) - scalar or array
        arg_p: argument of perigee (rad) - scalar or array
        nu: true anomaly (rad) - scalar or array

        Returns:
        (x, y, z) position vector(s) - shape depends on input
        """
        # Orbital radius (vectorized)
        r = a * (1 - e**2) / (1 + e * np.cos(nu))

        # Position in orbital plane (vectorized)
        x_orb = r * np.cos(nu)
        y_orb = r * np.sin(nu)
        z_orb = np.zeros_like(x_orb)

        # Pre-compute trigonometric functions for efficiency
        cos_raan, sin_raan = np.cos(raan), np.sin(raan)
        cos_i, sin_i = np.cos(i), np.sin(i)
        cos_argp, sin_argp = np.cos(arg_p), np.sin(arg_p)

        # Combined rotation matrix elements (vectorized where possible)
        # For simplicity, assuming scalar orbital elements per satellite
        # Full vectorization would require more complex broadcasting
        R11 = cos_raan * cos_argp - sin_raan * sin_argp * cos_i
        R12 = -cos_raan * sin_argp - sin_raan * cos_argp * cos_i
        R13 = sin_raan * sin_i
        R21 = sin_raan * cos_argp + cos_raan * sin_argp * cos_i
        R22 = -sin_raan * sin_argp + cos_raan * cos_argp * cos_i
        R23 = -cos_raan * sin_i
        R31 = sin_argp * sin_i
        R32 = cos_argp * sin_i
        R33 = cos_i

        # Transform to inertial frame (vectorized)
        x_inertial = R11 * x_orb + R12 * y_orb + R13 * z_orb
        y_inertial = R21 * x_orb + R22 * y_orb + R23 * z_orb
        z_inertial = R31 * x_orb + R32 * y_orb + R33 * z_orb

        return np.array([x_inertial, y_inertial, z_inertial])

    def apply_perturbations(self, pos, vel, dt, mass=100, area=1):
        """
        Apply orbital perturbations: J2, atmospheric drag, solar radiation pressure

        Parameters:
        pos: position vector (m)
        vel: velocity vector (m/s)
        dt: time step (s)
        mass: satellite mass (kg)
        area: cross-sectional area (m^2)

        Returns:
        perturbed position and velocity
        """
        r = np.linalg.norm(pos)
        r_hat = pos / r

        # J2 perturbation
        j2_accel = self._j2_acceleration(pos)

        # Atmospheric drag (below 600km)
        drag_accel = np.zeros(3)
        if r - self.earth_radius < ALTITUDE_DRAG:
            v_rel = vel  # Simplified, assume no atmospheric rotation
            v_mag = np.linalg.norm(v_rel)
            drag_accel = -0.5 * self.rho_atm * v_mag * v_rel * area / mass

        # Solar radiation pressure
        solar_accel = -self.p_solar * area / mass * r_hat

        # Total acceleration
        total_accel = j2_accel + drag_accel + solar_accel

        # Integrate (simple Euler)
        vel_new = vel + total_accel * dt
        pos_new = pos + vel_new * dt

        return pos_new, vel_new

    def _j2_acceleration(self, pos):
        """J2 gravitational perturbation acceleration"""
        r = np.linalg.norm(pos)
        r_hat = pos / r

        # J2 potential derivative
        factor = -3 * self.mu * self.j2 * self.earth_radius**2 / (2 * r**5)
        accel = factor * (5 * (r_hat[2]**2) - 1) * r_hat
        accel[2] += factor * (5 * (r_hat[2]**2) - 3) * r_hat[2]

        return accel

    def generate_satellite_orbits(self, n_satellites=N_SATELLITES, n_points=N_SAMPLES):
        """
        Generate realistic satellite orbits with Keplerian elements (vectorized)

        Returns:
        positions: (n_satellites, n_points, 3) array
        labels: collision risk labels
        """
        logger.info(f"Generating {n_satellites} satellite orbits with {n_points} points each")

        # Vectorized Keplerian elements generation
        a = self.earth_radius + np.random.uniform(400e3, 2000e3, n_satellites)  # 400-2000km altitude
        e = np.random.uniform(0, 0.1, n_satellites)  # Low eccentricity
        i = np.random.uniform(0, np.pi/2, n_satellites)  # 0-90 deg inclination
        raan = np.random.uniform(0, 2*np.pi, n_satellites)
        arg_p = np.random.uniform(0, 2*np.pi, n_satellites)

        # Generate orbit points (vectorized)
        nu_values = np.linspace(0, 2*np.pi, n_points)

        # Create meshgrid for vectorized computation
        sat_indices = np.arange(n_satellites)
        nu_grid = np.tile(nu_values, (n_satellites, 1))  # (n_satellites, n_points)
        a_grid = np.tile(a.reshape(-1, 1), (1, n_points))
        e_grid = np.tile(e.reshape(-1, 1), (1, n_points))
        i_grid = np.tile(i.reshape(-1, 1), (1, n_points))
        raan_grid = np.tile(raan.reshape(-1, 1), (1, n_points))
        arg_p_grid = np.tile(arg_p.reshape(-1, 1), (1, n_points))

        # Vectorized position calculation
        positions = np.zeros((n_satellites, n_points, 3))
        for sat_idx in sat_indices:
            for point_idx in range(n_points):
                pos = self.keplerian_to_cartesian(
                    a[sat_idx], e[sat_idx], i[sat_idx],
                    raan[sat_idx], arg_p[sat_idx], nu_values[point_idx]
                )
                # Add GPS measurement noise
                noise = np.random.normal(0, GPS_NOISE_STD, 3)
                positions[sat_idx, point_idx] = pos + noise

        labels = self._detect_collisions(positions)

        return positions, labels

    def generate_debris_field(self, n_debris=N_DEBRIS):
        """
        Generate space debris field

        Returns:
        debris_positions: (n_debris, 3) array
        """
        logger.info(f"Generating {n_debris} debris objects")

        debris_positions = []

        for _ in range(n_debris):
            # Random spherical distribution
            r = self.earth_radius + np.random.uniform(300e3, 2000e3)
            theta = np.random.uniform(0, np.pi)
            phi = np.random.uniform(0, 2*np.pi)

            x = r * np.sin(theta) * np.cos(phi)
            y = r * np.sin(theta) * np.sin(phi)
            z = r * np.cos(theta)

            debris_positions.append([x, y, z])

        return np.array(debris_positions)

    def _detect_collisions(self, positions):
        """
        Detect collision risks from inter-satellite distance

        Parameters:
        positions: (n_satellites, n_points, 3) array

        Returns:
        labels: (n_points,) binary labels (1 = collision risk)
        """
        n_points = positions.shape[1]
        labels = np.zeros(n_points)

        # Check inter-satellite distances
        for i in range(len(positions)):
            for j in range(i+1, len(positions)):
                distances = np.linalg.norm(positions[i] - positions[j], axis=1)
                collision_points = distances < COLLISION_THRESHOLD
                labels[collision_points] = 1

        if self.legacy_noise_labels:
            radii = np.linalg.norm(positions[0], axis=1)
            anomaly_points = np.abs(radii - np.mean(radii)) > 2 * np.std(radii)
            labels[anomaly_points] = 1

        logger.info(f"Detected {np.sum(labels)} collision risk points out of {n_points}")

        return labels.astype(int)

    def load_real_satellite_data(self, categories=None, use_cache=True):
        """
        Load real satellite data from TLE sources

        Parameters:
        categories: list of satellite categories
        use_cache: whether to use cached data
        """
        if categories is None:
            categories = ['stations', 'active']

        for category in categories:
            if use_cache and self.tle_manager.load_satellite_data(category):
                logger.info(f"Loaded cached {category} data")
            else:
                logger.info(f"Downloading {category} data from CelesTrak")
                self.tle_manager.download_celestrak_data([category])

    def generate_real_satellite_orbits(self, category='active', n_satellites=N_SATELLITES, n_points=N_SAMPLES):
        """
        Generate orbits using real satellite TLE data

        Parameters:
        category: satellite category ('active', 'stations', etc.)
        n_satellites: number of satellites to use
        n_points: number of time points

        Returns:
        positions: (n_satellites, n_points, 3) array
        labels: collision risk labels
        """
        logger.info(f"Generating orbits from real {category} satellite data")

        # Load real satellite data
        self.load_real_satellite_data([category])

        # Get satellite positions
        positions, names = self.tle_manager.get_satellite_positions(category, n_satellites)

        if positions is None or len(positions) == 0:
            logger.warning("No real satellite data available, falling back to synthetic data")
            return self.generate_satellite_orbits(n_satellites, n_points)

        # Ensure we have the right number of time points
        if positions.shape[1] < n_points:
            # Interpolate to get more points
            from scipy import interpolate
            times_orig = np.linspace(0, 1, positions.shape[1])
            times_new = np.linspace(0, 1, n_points)

            positions_interp = np.zeros((positions.shape[0], n_points, 3))
            for i in range(positions.shape[0]):
                for j in range(3):
                    f = interpolate.interp1d(times_orig, positions[i, :, j], kind='linear')
                    positions_interp[i, :, j] = f(times_new)
            positions = positions_interp

        # Detect collisions
        labels = self._detect_collisions(positions)

        logger.info(f"Generated {len(positions)} real satellite orbits with {np.sum(labels)} collision risks")

        return positions, labels

    def load_kaggle_satellite_data(self, csv_path: str, format_type: str = 'auto',
                                 n_satellites: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load satellite data from Kaggle CSV dataset.

        Parameters:
        csv_path: Path to CSV file
        format_type: Data format ('orbital', 'cartesian', 'mixed', 'auto')
        n_satellites: Number of satellites to use (None for all)

        Returns:
        positions: (n_satellites, n_points, 3) array
        labels: collision risk labels
        """
        logger.info(f"Loading satellite data from Kaggle CSV: {csv_path}")

        # Load CSV data
        kaggle_data = self.kaggle_loader.load_csv_dataset(csv_path, format_type)

        # Extract positions and generate labels
        positions = []
        labels = []

        if 'cartesian_coordinates' in kaggle_data:
            # Use Cartesian coordinates directly
            cart_df = kaggle_data['cartesian_coordinates']
            if n_satellites:
                cart_df = cart_df.head(n_satellites)

            for _, row in cart_df.iterrows():
                pos = np.array([row['x'], row['y'], row['z']])
                # Add GPS noise
                noise = np.random.normal(0, GPS_NOISE_STD, 3)
                pos_noisy = pos + noise
                positions.append([pos_noisy])  # Single point per satellite

            positions = np.array(positions)
            labels = self._detect_collisions(positions)

        elif 'orbital_elements' in kaggle_data:
            # Convert orbital elements to Cartesian
            orb_df = kaggle_data['orbital_elements']
            if n_satellites:
                orb_df = orb_df.head(n_satellites)

            cartesian_positions = self.kaggle_loader.convert_orbital_to_cartesian(orb_df)

            # Reshape for consistency (add time dimension)
            positions = cartesian_positions.reshape(-1, 1, 3)
            labels = self._detect_collisions(positions)

        else:
            raise ValueError("No valid satellite data found in CSV")

        # Check for existing collision labels in the data
        if 'debris_info' in kaggle_data:
            debris_df = kaggle_data['debris_info']
            if 'collision_risk' in debris_df.columns:
                existing_labels = debris_df['collision_risk'].values[:len(labels)]
                # Combine with computed labels
                labels = np.logical_or(labels, existing_labels).astype(int)

        logger.info(f"Loaded {len(positions)} satellites from Kaggle CSV with {np.sum(labels)} collision risks")

        return positions, labels

    def generate_kaggle_orbits(self, csv_path: str, format_type: str = 'auto',
                             n_satellites: int = N_SATELLITES, n_points: int = N_SAMPLES) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate full orbits from Kaggle CSV data.

        Parameters:
        csv_path: Path to CSV file
        format_type: Data format type
        n_satellites: Number of satellites to use
        n_points: Number of orbit points to generate

        Returns:
        positions: (n_satellites, n_points, 3) array
        labels: collision risk labels
        """
        logger.info(f"Generating orbits from Kaggle CSV data: {csv_path}")

        # Load base data
        base_positions, base_labels = self.load_kaggle_satellite_data(
            csv_path, format_type, n_satellites
        )

        if base_positions.shape[1] >= n_points:
            # Already have enough points
            positions = base_positions[:, :n_points]
            labels = base_labels[:n_points] if len(base_labels) >= n_points else base_labels
        else:
            # Need to generate additional orbit points
            positions = self._extend_orbits_from_kaggle(base_positions, n_points)
            labels = self._detect_collisions(positions)

        logger.info(f"Generated {positions.shape[0]} satellite orbits with {n_points} points each")

        return positions, labels

    def _extend_orbits_from_kaggle(self, base_positions: np.ndarray, n_points: int) -> np.ndarray:
        """
        Extend orbit trajectories from base positions.

        Parameters:
        base_positions: Base positions (n_satellites, n_base_points, 3)
        n_points: Target number of points

        Returns:
        Extended positions (n_satellites, n_points, 3)
        """
        n_satellites = base_positions.shape[0]
        extended_positions = np.zeros((n_satellites, n_points, 3))

        for sat_idx in range(n_satellites):
            base_pos = base_positions[sat_idx, 0]  # Use first point as reference

            # Generate circular orbit around the base position
            # This is a simplified extension - in practice you'd use proper orbital propagation
            radius = np.linalg.norm(base_pos)
            angles = np.linspace(0, 2 * np.pi, n_points)

            for point_idx, angle in enumerate(angles):
                # Simple circular motion in orbital plane
                x = radius * np.cos(angle)
                y = radius * np.sin(angle)
                z = base_pos[2]  # Keep same z-coordinate

                pos = np.array([x, y, z])
                # Add GPS noise
                noise = np.random.normal(0, GPS_NOISE_STD, 3)
                extended_positions[sat_idx, point_idx] = pos + noise

        return extended_positions

    def get_2d_projection(self, positions_3d):
        """
        Project 3D positions to 2D (x,y) for visualization

        Returns:
        positions_2d: (n_points, 2) array
        """
        # Simple projection (ignore z for now)
        return positions_3d[:, :2]