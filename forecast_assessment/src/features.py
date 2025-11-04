"""
Feature Engineering Module - CORRECTED FOR ASSESSMENT
As per requirements: hour-of-day (sin/cos), day-of-week, short lags (1,2,3), 24h rolling mean, temperature
"""

import pandas as pd
import numpy as np
from config import Config

class FeatureEngineering:
    """Create features for demand forecasting"""

    def __init__(self, demand_data, weather_data=None):
        self.demand_data = demand_data.copy()
        self.weather_data = weather_data
        self.feature_names = []

    def create_temporal_features(self, df):
        """Create time-based features - hour-of-day (sin/cos) and day-of-week"""
        df['hour'] = df.index.hour
        # Hour of day - cyclical encoding (as per assessment)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

        # Day of week
        df['dayofweek'] = df.index.dayofweek
        df['dayofweek_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
        df['dayofweek_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)

        df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
        df['hour_x_weekend'] = df['hour'] * df['is_weekend']

        return df

    def create_lag_features(self, df):
        """Create lagged demand features - short lags (1, 2, 3) as per assessment"""
        for lag in Config.LAG_FEATURES:
            df[f'lag_{lag}'] = df['demand_kwh'].shift(lag)
        return df

    def create_rolling_features(self, df):
        """Create rolling window statistics - 24-hour rolling mean as per assessment"""
        for window in Config.ROLLING_WINDOWS:
            df[f'rolling_mean_{window}'] = df['demand_kwh'].shift(1).rolling(
                window=window, min_periods=max(1, window // 2)
            ).mean()
            # Also add std for better model performance
            df[f'rolling_std_{window}'] = df['demand_kwh'].shift(1).rolling(
                window=window, min_periods=max(1, window // 2)
            ).std()
        return df

    def create_trend_features(self, df):
        """Create trend indicators"""
        for i in range(1, 7):
            df[f'lag_{i}_temp'] = df['demand_kwh'].shift(i)
        recent_cols = [f'lag_{i}_temp' for i in range(1, 7)]
        df['recent_trend'] = df[recent_cols].apply(
            lambda x: np.polyfit(range(6), x, 1)[0] if x.notna().all() else 0, axis=1
        )
        return df.drop(columns=recent_cols)

    def merge_weather_features(self, df):
        """Merge weather data - temperature if weather is used (as per assessment)"""
        if self.weather_data is None:
            return df

        # Remove existing weather columns to avoid overlap
        weather_cols = ['temperature', 'humidity', 'wind_speed', 'precipitation',
                        'temp_lag_1', 'temp_lag_2', 'temp_x_hour']
        existing = [col for col in weather_cols if col in df.columns]
        if existing:
            df = df.drop(columns=existing)

        # Merge weather data
        df = df.join(self.weather_data, how='left')

        # Create weather features (temperature focus as per assessment)
        if 'temperature' in df.columns:
            df['temp_lag_1'] = df['temperature'].shift(1)
            df['temp_lag_2'] = df['temperature'].shift(2)
            df['temp_x_hour'] = df['temperature'] * df['hour']

        # Fill missing weather values
        for col in ['temperature', 'humidity', 'wind_speed', 'precipitation']:
            if col in df.columns:
                df[col] = df[col].fillna(method='ffill').fillna(method='bfill').fillna(0)

        return df

    def create_features(self):
        """Create all features and return train/forecast splits"""
        df = self.demand_data.copy()
        df = self.create_temporal_features(df)
        df = self.create_lag_features(df)
        df = self.create_rolling_features(df)
        df = self.create_trend_features(df)
        df = self.merge_weather_features(df)

        # Create forecast horizon
        last_timestamp = df.index.max()
        forecast_timestamps = pd.date_range(
            start=last_timestamp + pd.Timedelta(hours=1),
            periods=Config.FORECAST_HORIZON,
            freq='1H',
            tz=Config.TIMEZONE
        )

        forecast_df = pd.DataFrame(index=forecast_timestamps)
        forecast_df['demand_kwh'] = np.nan
        forecast_df = self.create_temporal_features(forecast_df)

        # Combine for feature creation
        combined = pd.concat([df, forecast_df])
        for lag in Config.LAG_FEATURES:
            combined[f'lag_{lag}'] = combined['demand_kwh'].shift(lag)
        for window in Config.ROLLING_WINDOWS:
            combined[f'rolling_mean_{window}'] = combined['demand_kwh'].shift(1).rolling(
                window=window, min_periods=max(1, window // 2)
            ).mean()
            combined[f'rolling_std_{window}'] = combined['demand_kwh'].shift(1).rolling(
                window=window, min_periods=max(1, window // 2)
            ).std()
        combined = self.create_trend_features(combined)
        combined = self.merge_weather_features(combined)

        # Split back
        df = combined.loc[df.index]
        forecast_df = combined.loc[forecast_timestamps]

        # Define feature columns
        exclude_cols = ['demand_kwh', 'hour', 'dayofweek']
        feature_cols = [col for col in df.columns if col not in exclude_cols]

        # Training data
        train_data = df[feature_cols + ['demand_kwh']].dropna()
        X_train = train_data[feature_cols]
        y_train = train_data['demand_kwh']

        # Forecast data
        X_forecast = forecast_df[feature_cols].fillna(method='ffill').fillna(0)
        self.feature_names = feature_cols

        return X_train, y_train, X_forecast