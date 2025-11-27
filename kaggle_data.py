"""
Kaggle CSV Data Loader for satellite collision prediction
Supports various CSV formats containing orbital elements and satellite data
"""

import pandas as pd
import numpy as np
import logging
import os
from typing import Dict, List, Optional, Tuple, Union
from config import OUTPUT_DIR
from validation import DataValidator, ValidationError

logger = logging.getLogger(__name__)

class KaggleDataLoader:
    """
    Data loader for Kaggle satellite datasets in CSV format.

    Supports multiple data formats:
    - Orbital elements (Keplerian parameters)
    - Cartesian coordinates (ECI or ECEF)
    - Mixed formats with debris/collision information
    """

    def __init__(self):
        self.data_cache = {}
        self.kaggle_dir = os.path.join(OUTPUT_DIR, 'kaggle_data')
        os.makedirs(self.kaggle_dir, exist_ok=True)

    def load_csv_dataset(self, filepath: str, format_type: str = 'auto',
                        **kwargs) -> Dict[str, pd.DataFrame]:
        """
        Load satellite data from CSV file.

        Parameters:
        filepath: Path to CSV file (supports both relative and absolute paths)
        format_type: Data format ('orbital', 'cartesian', 'mixed', 'auto')
        **kwargs: Additional pandas read_csv parameters

        Returns:
        Dictionary containing loaded dataframes
        """
        # Normalize path for cross-platform compatibility
        filepath = os.path.normpath(filepath)

        # Expand user directory (~) if present
        filepath = os.path.expanduser(filepath)

        # Handle Windows-specific path issues
        if os.name == 'nt':  # Windows
            # Convert forward slashes to backslashes for Windows
            filepath = filepath.replace('/', '\\')
            # Handle UNC paths and network drives
            if filepath.startswith('\\\\') or (len(filepath) > 1 and filepath[1] == ':'):
                pass  # UNC or absolute Windows path, keep as is
            else:
                # Convert to absolute path
                filepath = os.path.abspath(filepath)

        # Check if file exists with better error handling
        if not os.path.isfile(filepath):
            # Try to provide more helpful error message
            abs_path = os.path.abspath(filepath)
            if not os.path.exists(os.path.dirname(abs_path)):
                raise FileNotFoundError(f"Directory does not exist: {os.path.dirname(abs_path)}")
            else:
                raise FileNotFoundError(f"CSV file not found: {filepath} (absolute path: {abs_path})")

        logger.info(f"Loading Kaggle dataset from {filepath}")
        logger.info(f"Absolute path: {os.path.abspath(filepath)}")
        logger.info(f"Path exists: {os.path.exists(filepath)}")
        logger.info(f"Is file: {os.path.isfile(filepath)}")
        logger.info(f"Directory exists: {os.path.exists(os.path.dirname(filepath))}")

        try:
            # Read CSV with flexible options
            df = pd.read_csv(filepath, **kwargs)
            logger.info(f"Loaded {len(df)} rows with columns: {list(df.columns)}")

            # Auto-detect format if not specified
            if format_type == 'auto':
                format_type = self._detect_format(df)

            logger.info(f"Detected format: {format_type}")

            # Process based on format
            if format_type == 'orbital':
                processed_data = self._process_orbital_data(df)
            elif format_type == 'cartesian':
                processed_data = self._process_cartesian_data(df)
            elif format_type == 'mixed':
                processed_data = self._process_mixed_data(df)
            else:
                raise ValueError(f"Unsupported format type: {format_type}")

            # Cache the processed data
            cache_key = os.path.basename(filepath)
            self.data_cache[cache_key] = processed_data

            return processed_data

        except Exception as e:
            logger.error(f"Failed to load CSV dataset: {str(e)}")
            raise

    def _detect_format(self, df: pd.DataFrame) -> str:
        """Auto-detect the data format based on column names."""
        columns = set(df.columns.str.lower())

        # Check for orbital elements
        orbital_indicators = {'semi_major_axis', 'eccentricity', 'inclination',
                            'raan', 'arg_perigee', 'true_anomaly', 'a', 'e', 'i',
                            'raan', 'omega', 'nu', 'mean_anomaly', 'm'}

        # Check for Cartesian coordinates
        cartesian_indicators = {'x', 'y', 'z', 'vx', 'vy', 'vz',
                              'position_x', 'position_y', 'position_z'}

        # Check for debris/collision info
        debris_indicators = {'collision_risk', 'debris', 'collision_probability',
                           'risk_level', 'danger_zone'}

        orbital_score = len(columns.intersection(orbital_indicators))
        cartesian_score = len(columns.intersection(cartesian_indicators))
        debris_score = len(columns.intersection(debris_indicators))

        if orbital_score > cartesian_score and orbital_score > 0:
            return 'orbital'
        elif cartesian_score > orbital_score and cartesian_score > 0:
            return 'cartesian'
        elif debris_score > 0 or (orbital_score > 0 and cartesian_score > 0):
            return 'mixed'
        else:
            # Default to mixed if unclear
            logger.warning("Could not clearly detect format, defaulting to mixed")
            return 'mixed'

    def _process_orbital_data(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Process orbital elements data."""
        logger.info("Processing orbital elements data")

        # Standardize column names
        column_mapping = {
            'semi_major_axis': 'a', 'eccentricity': 'e', 'inclination': 'i',
            'raan': 'raan', 'arg_perigee': 'arg_perigee', 'omega': 'arg_perigee',
            'true_anomaly': 'nu', 'mean_anomaly': 'M'
        }

        df_processed = df.copy()
        df_processed.columns = df_processed.columns.str.lower()

        # Rename columns to standard names
        for old_name, new_name in column_mapping.items():
            if old_name in df_processed.columns:
                df_processed = df_processed.rename(columns={old_name: new_name})

        # Validate required orbital elements
        required_cols = ['a', 'e', 'i']
        missing_cols = [col for col in required_cols if col not in df_processed.columns]

        if missing_cols:
            raise ValidationError(f"Missing required orbital elements: {missing_cols}")

        # Convert angles to radians if they're in degrees
        angle_cols = ['i', 'raan', 'arg_perigee', 'nu', 'M']
        for col in angle_cols:
            if col in df_processed.columns:
                # Check if values are in degrees (likely if max > 2*pi)
                if df_processed[col].max() > 2 * np.pi:
                    logger.info(f"Converting {col} from degrees to radians")
                    df_processed[col] = np.radians(df_processed[col])

        # Add satellite IDs if not present
        if 'satellite_id' not in df_processed.columns:
            df_processed['satellite_id'] = range(len(df_processed))

        return {'orbital_elements': df_processed}

    def _process_cartesian_data(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Process Cartesian coordinates data."""
        logger.info("Processing Cartesian coordinates data")

        df_processed = df.copy()
        df_processed.columns = df_processed.columns.str.lower()

        # Standardize coordinate column names
        coord_mapping = {
            'position_x': 'x', 'position_y': 'y', 'position_z': 'z',
            'velocity_x': 'vx', 'velocity_y': 'vy', 'velocity_z': 'vz'
        }

        for old_name, new_name in coord_mapping.items():
            if old_name in df_processed.columns:
                df_processed = df_processed.rename(columns={old_name: new_name})

        # Validate required coordinates
        required_coords = ['x', 'y', 'z']
        missing_coords = [coord for coord in required_coords if coord not in df_processed.columns]

        if missing_coords:
            raise ValidationError(f"Missing required coordinates: {missing_coords}")

        # Validate coordinate values (basic check for finiteness)
        for coord in required_coords:
            values = df_processed[coord].values
            if not np.all(np.isfinite(values)):
                raise ValidationError(f"Coordinate {coord} contains non-finite values")
            if np.any(np.abs(values) > 1e8):  # Basic sanity check
                logger.warning(f"Coordinate {coord} contains unusually large values")

        # Add satellite IDs if not present
        if 'satellite_id' not in df_processed.columns:
            df_processed['satellite_id'] = range(len(df_processed))

        return {'cartesian_coordinates': df_processed}

    def _process_mixed_data(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Process mixed format data with both orbital and Cartesian data."""
        logger.info("Processing mixed format data")

        df_processed = df.copy()
        df_processed.columns = df_processed.columns.str.lower()

        result = {}

        # Try to extract orbital data
        orbital_cols = ['a', 'e', 'i', 'raan', 'arg_perigee', 'nu', 'semi_major_axis',
                       'eccentricity', 'inclination', 'omega', 'true_anomaly', 'mean_anomaly']

        orbital_data = df_processed[[col for col in orbital_cols if col in df_processed.columns]]
        if len(orbital_data.columns) >= 3:  # At least a, e, i
            result.update(self._process_orbital_data(df_processed))

        # Try to extract Cartesian data
        cartesian_cols = ['x', 'y', 'z', 'vx', 'vy', 'vz', 'position_x', 'position_y', 'position_z']
        cartesian_data = df_processed[[col for col in cartesian_cols if col in df_processed.columns]]
        if len(cartesian_data.columns) >= 3:  # At least x, y, z
            result.update(self._process_cartesian_data(df_processed))

        # Extract debris/collision information
        debris_cols = ['collision_risk', 'debris', 'collision_probability', 'risk_level',
                      'danger_zone', 'collision_flag', 'debris_type']

        debris_data = df_processed[[col for col in debris_cols if col in df_processed.columns]]
        if len(debris_data.columns) > 0:
            result['debris_info'] = debris_data
            logger.info(f"Extracted debris/collision info: {list(debris_data.columns)}")

        if not result:
            raise ValidationError("Could not extract any valid satellite data from mixed format")

        return result

    def convert_orbital_to_cartesian(self, orbital_df: pd.DataFrame) -> np.ndarray:
        """
        Convert orbital elements to Cartesian coordinates.

        Parameters:
        orbital_df: DataFrame with orbital elements

        Returns:
        Array of Cartesian coordinates (N, 3)
        """
        from physics import OrbitalMechanics

        physics = OrbitalMechanics()
        positions = []

        for _, row in orbital_df.iterrows():
            try:
                # Extract orbital elements
                a = row.get('a', row.get('semi_major_axis'))
                e = row.get('e', row.get('eccentricity'))
                i = row.get('i', row.get('inclination'))
                raan = row.get('raan', 0)
                arg_p = row.get('arg_perigee', row.get('omega', 0))
                nu = row.get('nu', row.get('true_anomaly', 0))

                if pd.isna(a) or pd.isna(e) or pd.isna(i):
                    logger.warning("Missing orbital elements, skipping row")
                    continue

                # Convert to Cartesian
                pos = physics.keplerian_to_cartesian(float(a), float(e), float(i),
                                                   float(raan), float(arg_p), float(nu))
                positions.append(pos)

            except Exception as e:
                logger.warning(f"Failed to convert orbital elements: {str(e)}")
                continue

        if not positions:
            raise ValidationError("No valid Cartesian coordinates could be generated")

        return np.array(positions)

    def generate_collision_labels(self, positions: np.ndarray,
                                collision_threshold: float = 1000.0) -> np.ndarray:
        """
        Generate collision risk labels based on inter-satellite distances.

        Parameters:
        positions: Array of positions (N, 3)
        collision_threshold: Distance threshold for collision risk (meters)

        Returns:
        Binary labels (N,) where 1 indicates collision risk
        """
        from physics import OrbitalMechanics

        physics = OrbitalMechanics()
        labels = physics._detect_collisions(positions.reshape(1, -1, 3))

        return labels

    def save_processed_data(self, data: Dict[str, pd.DataFrame], filename: str):
        """Save processed data to pickle file for faster loading."""
        import pickle

        filepath = os.path.join(self.kaggle_dir, filename)
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)

        logger.info(f"Saved processed data to {filepath}")

    def load_processed_data(self, filename: str) -> Dict[str, pd.DataFrame]:
        """Load processed data from pickle file."""
        import pickle

        filepath = os.path.join(self.kaggle_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Processed data file not found: {filepath}")

        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        logger.info(f"Loaded processed data from {filepath}")
        return data

    def get_dataset_info(self, data: Dict[str, pd.DataFrame]) -> Dict:
        """Get information about the loaded dataset."""
        info = {
            'data_types': list(data.keys()),
            'total_samples': 0,
            'satellite_count': 0,
            'collision_risks': 0
        }

        for key, df in data.items():
            info['total_samples'] += len(df)

            if 'satellite_id' in df.columns:
                info['satellite_count'] = max(info['satellite_count'], df['satellite_id'].nunique())

            # Check for collision/debris info
            risk_cols = ['collision_risk', 'collision_probability', 'danger_zone']
            for col in risk_cols:
                if col in df.columns:
                    risk_count = df[col].sum() if df[col].dtype in ['int64', 'float64'] else 0
                    info['collision_risks'] = max(info['collision_risks'], risk_count)

        return info