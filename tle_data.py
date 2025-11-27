"""
TLE (Two-Line Element) data module for real satellite orbital data
Downloads and parses satellite data from CelesTrak and Space-Track
"""

import requests
import logging
import numpy as np
from datetime import datetime, timedelta
from skyfield.api import load, EarthSatellite, wgs84
from config import OUTPUT_DIR
import os
import json

logger = logging.getLogger(__name__)

class TLEDataManager:
    """Manages TLE data download and parsing for real satellites"""

    def __init__(self):
        self.ts = load.timescale()
        self.satellites = {}
        self.tle_data = {}

        # Create TLE data directory
        self.tle_dir = os.path.join(OUTPUT_DIR, 'tle_data')
        os.makedirs(self.tle_dir, exist_ok=True)

    def download_celestrak_data(self, categories=None):
        """
        Download TLE data from CelesTrak

        Parameters:
        categories: list of satellite categories to download
        """
        if categories is None:
            categories = ['stations', 'active', 'visual']  # ISS, active satellites, visual satellites

        base_url = "https://celestrak.org/NORAD/elements/gp.php"

        for category in categories:
            try:
                params = {'GROUP': category, 'FORMAT': 'tle'}
                response = requests.get(base_url, params=params)
                response.raise_for_status()

                filename = f"{category}.txt"
                filepath = os.path.join(self.tle_dir, filename)

                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(response.text)

                logger.info(f"Downloaded {category} TLE data to {filepath}")

                # Parse the downloaded data
                self._parse_tle_file(filepath, category)

            except Exception as e:
                logger.error(f"Failed to download {category} data: {str(e)}")

    def _parse_tle_file(self, filepath, category):
        """Parse TLE file and create satellite objects"""
        try:
            satellites = load.tle_file(filepath)
            self.satellites[category] = satellites

            # Store TLE data
            self.tle_data[category] = []
            with open(filepath, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            for i in range(0, len(lines), 3):
                if i + 2 < len(lines):
                    name = lines[i].strip()
                    line1 = lines[i+1].strip()
                    line2 = lines[i+2].strip()
                    self.tle_data[category].append({
                        'name': name,
                        'line1': line1,
                        'line2': line2
                    })

            logger.info(f"Parsed {len(satellites)} satellites from {category}")

        except Exception as e:
            logger.error(f"Failed to parse {filepath}: {str(e)}")

    def get_satellite_positions(self, category, n_satellites=None, times=None):
        """
        Get positions of satellites at given times

        Parameters:
        category: satellite category
        n_satellites: number of satellites to use (None for all)
        times: time array (default: current time + 24 hours)

        Returns:
        positions: (n_satellites, n_times, 3) array in meters
        names: list of satellite names
        """
        if category not in self.satellites:
            logger.error(f"Category {category} not loaded")
            return None, None

        satellites = self.satellites[category]
        if n_satellites:
            satellites = satellites[:n_satellites]

        if times is None:
            # Generate times for next 24 hours
            t0 = self.ts.now()
            times = self.ts.utc(t0.utc.year, t0.utc.month, t0.utc.day,
                              t0.utc.hour, range(0, 24*60, 10))  # Every 10 minutes

        positions = []
        names = []

        for sat in satellites:
            try:
                # Get positions
                geocentric = sat.at(times)
                subpoint = wgs84.subpoint(geocentric)

                # Convert to Cartesian coordinates (meters)
                x = geocentric.position.km * 1000  # Convert km to m
                positions.append(x.T)  # Shape: (n_times, 3)
                names.append(sat.name)

            except Exception as e:
                logger.warning(f"Failed to get position for {sat.name}: {str(e)}")
                continue

        if positions:
            positions = np.array(positions)  # Shape: (n_satellites, n_times, 3)
            return positions, names
        else:
            return None, None

    def get_keplerian_elements(self, category, n_satellites=None):
        """
        Extract Keplerian elements from TLE data

        Parameters:
        category: satellite category
        n_satellites: number of satellites

        Returns:
        elements: dict with Keplerian elements
        """
        if category not in self.tle_data:
            logger.error(f"Category {category} not loaded")
            return None

        tle_list = self.tle_data[category][:n_satellites] if n_satellites else self.tle_data[category]
        elements = []

        for tle in tle_list:
            try:
                # Parse TLE lines (simplified parsing)
                line1 = tle['line1']
                line2 = tle['line2']

                # Extract basic elements from TLE
                # This is a simplified parser - in production use a proper TLE library
                inclination = float(line2[8:16])  # degrees
                raan = float(line2[17:25])  # degrees
                eccentricity = float('0.' + line2[26:33])  # dimensionless
                arg_perigee = float(line2[34:42])  # degrees
                mean_anomaly = float(line2[43:51])  # degrees
                mean_motion = float(line2[52:63])  # revs per day

                # Convert to radians where needed
                i_rad = np.radians(inclination)
                raan_rad = np.radians(raan)
                arg_p_rad = np.radians(arg_perigee)
                nu_rad = np.radians(mean_anomaly)

                # Calculate semi-major axis from mean motion
                # a^3 = GM / (2π * mean_motion/86400)^2
                mu = 3.986004418e14  # Earth GM
                n = mean_motion / 86400  # rad/s
                a = (mu / (n**2))**(1/3)  # meters

                elements.append({
                    'name': tle['name'],
                    'semi_major_axis': a,
                    'eccentricity': eccentricity,
                    'inclination': i_rad,
                    'raan': raan_rad,
                    'arg_perigee': arg_p_rad,
                    'true_anomaly': nu_rad,
                    'tle_line1': line1,
                    'tle_line2': line2
                })

            except Exception as e:
                logger.warning(f"Failed to parse TLE for {tle['name']}: {str(e)}")
                continue

        return elements

    def save_satellite_data(self, category, filename=None):
        """Save satellite data to JSON"""
        if filename is None:
            filename = f"{category}_data.json"

        filepath = os.path.join(self.tle_dir, filename)

        data = {
            'category': category,
            'timestamp': datetime.now().isoformat(),
            'tle_data': self.tle_data.get(category, []),
            'n_satellites': len(self.tle_data.get(category, []))
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

        logger.info(f"Saved satellite data to {filepath}")

    def load_satellite_data(self, category, filename=None):
        """Load satellite data from JSON"""
        if filename is None:
            filename = f"{category}_data.json"

        filepath = os.path.join(self.tle_dir, filename)

        if not os.path.exists(filepath):
            logger.error(f"File {filepath} not found")
            return False

        try:
            with open(filepath, 'r') as f:
                data = json.load(f)

            self.tle_data[category] = data['tle_data']

            # Recreate satellite objects
            satellites = []
            for tle in data['tle_data']:
                try:
                    sat = EarthSatellite(tle['line1'], tle['line2'], tle['name'])
                    satellites.append(sat)
                except:
                    continue

            self.satellites[category] = satellites
            logger.info(f"Loaded {len(satellites)} satellites from {filepath}")
            return True

        except Exception as e:
            logger.error(f"Failed to load {filepath}: {str(e)}")
            return False

    def get_collision_candidates(self, category1, category2, max_distance=1000):
        """
        Find potential collision candidates between two satellite categories

        Parameters:
        category1, category2: satellite categories
        max_distance: maximum distance for collision risk (meters)

        Returns:
        candidates: list of potential collision pairs
        """
        if category1 not in self.satellites or category2 not in self.satellites:
            logger.error("Satellite categories not loaded")
            return []

        sats1 = self.satellites[category1]
        sats2 = self.satellites[category2]

        candidates = []
        t = self.ts.now()

        for i, sat1 in enumerate(sats1):
            for j, sat2 in enumerate(sats2):
                try:
                    pos1 = sat1.at(t).position.km * 1000  # meters
                    pos2 = sat2.at(t).position.km * 1000  # meters

                    distance = np.linalg.norm(pos1 - pos2)

                    if distance <= max_distance:
                        candidates.append({
                            'sat1': sat1.name,
                            'sat2': sat2.name,
                            'distance': distance,
                            'position1': pos1.tolist(),
                            'position2': pos2.tolist()
                        })

                except Exception as e:
                    continue

        logger.info(f"Found {len(candidates)} potential collision candidates")
        return candidates