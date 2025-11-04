"""
Data Preparation Module - CORRECTED FOR ASSESSMENT
Handles CEEW dataset and weather integration as per requirements
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
from config import Config

class DataPreparation:
    """Prepare CEEW smart meter data for forecasting"""

    def __init__(self, city, data_path, history_days=7, forecast_origin=None):
        """
        Initialize data preparation

        Args:
            city: City name ('Bareilly' or 'Mathura')
            data_path: Path to raw data file
            history_days: Number of historical days to use
            forecast_origin: Datetime of forecast origin (T)
        """
        self.city = city
        self.data_path = data_path
        self.history_days = history_days
        self.forecast_origin = forecast_origin or Config.FORECAST_ORIGIN

        # Audit trails
        self.gaps_filled = 0
        self.outliers_capped = 0
        self.preprocessing_log = []
        self.OUTLIER_LOWER_PERCENTILE = Config.OUTLIER_LOWER_PERCENTILE
        self.OUTLIER_UPPER_PERCENTILE = Config.OUTLIER_UPPER_PERCENTILE

    def load_raw_data(self):
        """Load and filter raw data from CEEW format"""
        try:
            # Load CSV
            df = pd.read_csv(self.data_path)

            print(f"📊 Loaded data with columns: {df.columns.tolist()}")
            print(f"📊 Data shape: {df.shape}")

            # Handle CEEW dataset column names
            column_mapping = {}

            for col in df.columns:
                col_lower = col.lower()
                # Timestamp column
                if 'timestamp' in col_lower or col.startswith('x_'):
                    column_mapping[col] = 'Timestamp'
                # Power/kWh column
                elif 'kwh' in col_lower or col.startswith('t_'):
                    column_mapping[col] = 'Power_kW'
                # Meter column
                elif 'meter' in col_lower:
                    column_mapping[col] = 'Meter'

            if column_mapping:
                df = df.rename(columns=column_mapping)
                print(f"✓ Renamed columns: {column_mapping}")

            # Add City column if not present
            if 'City' not in df.columns:
                if 'Meter' in df.columns:
                    # Extract city from meter code (BR = Bareilly, MH = Mathura)
                    df['City'] = df['Meter'].str[:2].map({
                        'BR': 'Bareilly',
                        'MH': 'Mathura'
                    })
                    print(f"✓ Extracted city from Meter column")
                else:
                    # Fallback: use the requested city
                    df['City'] = self.city
                    print(f"✓ Added City column: {self.city}")

            # Filter by city
            df = df[df['City'] == self.city].copy()
            print(f"✓ Filtered to {self.city}: {len(df)} records")

            if len(df) == 0:
                raise ValueError(f"No data found for city: {self.city}")

            # Parse timestamp
            if 'Timestamp' not in df.columns:
                raise ValueError(f"Timestamp column not found. Available: {df.columns.tolist()}")

            df['timestamp'] = pd.to_datetime(df['Timestamp'])
            df = df.set_index('timestamp')

            # Ensure timezone
            if df.index.tz is None:
                df.index = df.index.tz_localize(Config.TIMEZONE)
            else:
                df.index = df.index.tz_convert(Config.TIMEZONE)

            # Get power column
            if 'Power_kW' not in df.columns:
                raise ValueError(f"Power_kW column not found. Available: {df.columns.tolist()}")

            df = df[['Power_kW']].rename(columns={'Power_kW': 'power_kw'})

            # Convert to numeric and handle any non-numeric values
            df['power_kw'] = pd.to_numeric(df['power_kw'], errors='coerce')

            # Drop any NaN values from conversion
            initial_len = len(df)
            df = df.dropna()
            if len(df) < initial_len:
                print(f"⚠ Dropped {initial_len - len(df)} non-numeric power values")

            print(f"✓ Data loaded successfully: {len(df)} records")
            print(f"✓ Date range: {df.index.min()} to {df.index.max()}")

            return df

        except FileNotFoundError:
            print(f"⚠ Data file not found at: {self.data_path}")
            return self._generate_synthetic_data()
        except Exception as e:
            print(f"⚠ Error loading data: {e}")
            print(f"⚠ Falling back to synthetic data")
            return self._generate_synthetic_data()

    def _generate_synthetic_data(self):
        """Generate synthetic data for testing when real data unavailable"""
        print(f"🔧 Generating synthetic data for {self.city}")

        # Create timestamps at 3-minute intervals
        end_time = self.forecast_origin
        start_time = end_time - timedelta(days=self.history_days + 1)

        timestamps = pd.date_range(
            start=start_time,
            end=end_time,
            freq='3T',  # 3-minute frequency
            tz=Config.TIMEZONE
        )

        # Generate realistic electricity demand pattern
        n = len(timestamps)
        hours = timestamps.hour + timestamps.minute / 60.0

        # Base load with daily cycle (peak in afternoon, low at night)
        base_load = 100 + 50 * np.sin(2 * np.pi * (hours - 6) / 24)

        # Weekly pattern (higher on weekdays)
        weekly_pattern = 10 * (timestamps.dayofweek < 5)

        # Add realistic noise
        noise = np.random.normal(0, 5, n)

        # Combine patterns
        power_kw = base_load + weekly_pattern + noise
        power_kw = np.maximum(power_kw, 20)  # Minimum load

        df = pd.DataFrame({'power_kw': power_kw}, index=timestamps)

        print(f"✓ Generated {len(df)} synthetic records")

        return df

    def aggregate_to_hourly(self, df):
        """Aggregate 3-minute data to hourly by summing (energy in kWh)"""

        # For 3-minute data: sum power and convert to kWh
        # Each 3-min reading × (3/60) hours = energy contribution
        hourly = df.resample(Config.RESAMPLE_FREQ).agg({
            'power_kw': lambda x: x.sum() * 3 / 60  # Convert to kWh
        }).rename(columns={'power_kw': 'demand_kwh'})

        self.preprocessing_log.append(
            f"Aggregated {len(df)} 3-min records to {len(hourly)} hourly records"
        )

        print(f"✓ Aggregated to hourly: {len(hourly)} records")

        return hourly

    def fill_gaps(self, df):
        """Fill small gaps with conservative interpolation"""

        # Create complete hourly index
        full_index = pd.date_range(
            start=df.index.min(),
            end=df.index.max(),
            freq='1H',
            tz=Config.TIMEZONE
        )

        df = df.reindex(full_index)

        # Identify gaps
        missing_mask = df['demand_kwh'].isna()
        n_missing = missing_mask.sum()

        if n_missing > 0:
            # Fill small gaps (< MAX_GAP_HOURS) with linear interpolation
            df['demand_kwh'] = df['demand_kwh'].interpolate(
                method=Config.GAP_FILL_METHOD,
                limit=Config.MAX_GAP_HOURS,
                limit_area='inside'
            )

            # For remaining gaps, use forward fill then backward fill
            df['demand_kwh'] = df['demand_kwh'].fillna(method='ffill', limit=3)
            df['demand_kwh'] = df['demand_kwh'].fillna(method='bfill', limit=3)

            # If still missing, use median
            if df['demand_kwh'].isna().any():
                median_val = df['demand_kwh'].median()
                df['demand_kwh'] = df['demand_kwh'].fillna(median_val)

            self.gaps_filled = n_missing
            self.preprocessing_log.append(
                f"Filled {n_missing} gaps using {Config.GAP_FILL_METHOD} interpolation"
            )

            print(f"✓ Filled {n_missing} gaps")

        return df

    def cap_outliers(self, df):
        """Cap extreme outliers using percentile-based method"""

        lower_bound = df['demand_kwh'].quantile(Config.OUTLIER_LOWER_PERCENTILE / 100)
        upper_bound = df['demand_kwh'].quantile(Config.OUTLIER_UPPER_PERCENTILE / 100)

        # Count outliers
        outliers_low = (df['demand_kwh'] < lower_bound).sum()
        outliers_high = (df['demand_kwh'] > upper_bound).sum()
        self.outliers_capped = outliers_low + outliers_high

        # Cap values
        df['demand_kwh'] = df['demand_kwh'].clip(lower=lower_bound, upper=upper_bound)

        if self.outliers_capped > 0:
            self.preprocessing_log.append(
                f"Capped {self.outliers_capped} outliers "
                f"(bounds: {lower_bound:.1f} - {upper_bound:.1f} kWh)"
            )
            print(f"✓ Capped {self.outliers_capped} outliers")

        return df

    def filter_history_window(self, df):
        """Filter to last N days before forecast origin"""

        # Ensure forecast_origin has timezone
        if self.forecast_origin.tzinfo is None:
            forecast_origin_tz = pd.Timestamp(self.forecast_origin).tz_localize(Config.TIMEZONE)
        else:
            forecast_origin_tz = pd.Timestamp(self.forecast_origin).tz_convert(Config.TIMEZONE)

        start_time = forecast_origin_tz - timedelta(days=self.history_days)

        df = df[df.index >= start_time].copy()
        df = df[df.index <= forecast_origin_tz].copy()

        self.preprocessing_log.append(
            f"Filtered to {self.history_days}-day window: "
            f"{df.index.min()} to {df.index.max()}"
        )

        print(f"✓ Filtered to {self.history_days}-day window: {len(df)} records")

        return df

    def prepare_data(self):
        """Execute full data preparation pipeline"""

        print("\n" + "="*60)
        print("DATA PREPARATION PIPELINE")
        print("="*60)

        # Load raw data
        raw_data = self.load_raw_data()

        # Aggregate to hourly
        hourly = self.aggregate_to_hourly(raw_data)

        # Fill gaps
        hourly = self.fill_gaps(hourly)

        # Cap outliers
        hourly = self.cap_outliers(hourly)

        # Filter to history window
        hourly = self.filter_history_window(hourly)

        print("="*60)
        print(f"✅ PREPARATION COMPLETE: {len(hourly)} hourly records ready")
        print("="*60 + "\n")

        return hourly

    def fetch_weather_data(self):
        """
        Fetch weather data from Open-Meteo API
        CORRECTED: Historical weather for training + forecast for prediction period
        """

        try:
            # Get coordinates
            coords = Config.CITY_COORDINATES.get(self.city)
            if not coords:
                return None

            # Calculate date range needed (history + forecast)
            start_date = self.forecast_origin - timedelta(days=self.history_days)
            end_date = self.forecast_origin + timedelta(days=1)

            print(f"🌤 Fetching weather data from {start_date.date()} to {end_date.date()}")

            # Fetch HISTORICAL weather data for training period
            historical_params = {
                'latitude': coords['latitude'],
                'longitude': coords['longitude'],
                'start_date': start_date.strftime('%Y-%m-%d'),
                'end_date': self.forecast_origin.strftime('%Y-%m-%d'),
                'hourly': ','.join(Config.WEATHER_VARIABLES),
                'timezone': 'Asia/Kolkata'
            }

            historical_url = 'https://archive-api.open-meteo.com/v1/archive'
            response_historical = requests.get(historical_url, params=historical_params, timeout=15)
            response_historical.raise_for_status()
            historical_data = response_historical.json()

            # Fetch FORECAST weather data for prediction period
            forecast_params = {
                'latitude': coords['latitude'],
                'longitude': coords['longitude'],
                'hourly': ','.join(Config.WEATHER_VARIABLES),
                'timezone': 'Asia/Kolkata',
                'forecast_days': 2
            }

            forecast_url = Config.WEATHER_API_URL
            response_forecast = requests.get(forecast_url, params=forecast_params, timeout=15)
            response_forecast.raise_for_status()
            forecast_data = response_forecast.json()

            # Parse historical data
            historical_hourly = historical_data.get('hourly', {})
            hist_timestamps = pd.to_datetime(historical_hourly['time'])
            historical_df = pd.DataFrame({
                'temperature': historical_hourly.get('temperature_2m', []),
                'humidity': historical_hourly.get('relative_humidity_2m', []),
                'wind_speed': historical_hourly.get('wind_speed_10m', []),
                'precipitation': historical_hourly.get('precipitation', [])
            }, index=hist_timestamps)

            # Parse forecast data
            forecast_hourly = forecast_data.get('hourly', {})
            fcst_timestamps = pd.to_datetime(forecast_hourly['time'])
            forecast_df = pd.DataFrame({
                'temperature': forecast_hourly.get('temperature_2m', []),
                'humidity': forecast_hourly.get('relative_humidity_2m', []),
                'wind_speed': forecast_hourly.get('wind_speed_10m', []),
                'precipitation': forecast_hourly.get('precipitation', [])
            }, index=fcst_timestamps)

            # Combine historical + forecast
            weather_df = pd.concat([historical_df, forecast_df])

            # Remove duplicates (keep first occurrence)
            weather_df = weather_df[~weather_df.index.duplicated(keep='first')]

            # Sort by timestamp
            weather_df = weather_df.sort_index()

            # Ensure timezone
            if weather_df.index.tz is None:
                weather_df.index = weather_df.index.tz_localize(Config.TIMEZONE)

            print(f"✓ Weather data fetched: {len(weather_df)} records")
            print(f"✓ Weather range: {weather_df.index.min()} to {weather_df.index.max()}")

            return weather_df

        except Exception as e:
            print(f"⚠ Weather API error: {e}")
            print(f"⚠ Proceeding without weather data")
            return None