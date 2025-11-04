"""Configuration file for forecasting project - CORRECTED FOR ASSESSMENT"""
from datetime import datetime

class Config:
    # Data Paths
    DATA_PATH = 'data/smart_meter_data.csv'

    # Output Directories - CORRECTED TO MATCH ASSESSMENT REQUIREMENTS
    ARTIFACTS_DIR = 'artifacts/fast_track'
    PLOTS_DIR = 'artifacts/fast_track/plots'
    REPORTS_DIR = 'reports'

    # Forecast Parameters
    FORECAST_HORIZON = 24 *7  # hours
    # Updated to match actual data end date (October 31, 2021)
    FORECAST_ORIGIN = datetime(2021, 10, 31, 23, 59, 59)

    # Data Preparation
    RESAMPLE_FREQ = '1H'  # Hourly
    TIMEZONE = 'Asia/Kolkata'  # IST

    # Gap filling
    MAX_GAP_HOURS = 2  # Maximum gap to fill with interpolation
    GAP_FILL_METHOD = 'linear'  # Interpolation method

    # Outlier handling
    OUTLIER_LOWER_PERCENTILE = 1  # 1st percentile
    OUTLIER_UPPER_PERCENTILE = 99  # 99th percentile

    # Weather API
    WEATHER_API_URL = 'https://api.open-meteo.com/v1/forecast'
    WEATHER_ARCHIVE_URL = 'https://archive-api.open-meteo.com/v1/archive'

    # Coordinates for cities
    CITY_COORDINATES = {
        'Bareilly': {'latitude': 28.364, 'longitude': 79.415},
        'Mathura': {'latitude': 27.492, 'longitude': 77.673}
    }

    WEATHER_VARIABLES = [
        'temperature_2m',
        'relative_humidity_2m',
        'wind_speed_10m',
        'precipitation'
    ]

    # Feature Engineering
    # CORRECTED: As per assessment - short lags (1, 2, 3), 24-hour rolling mean
    LAG_FEATURES = [1, 2, 3, 24]  # Removed 168 (1 week) for 7-day window
    ROLLING_WINDOWS = [24]  # Only 24-hour rolling mean as per assessment

    # Model Hyperparameters

    # Ridge Regression
    RIDGE_ALPHA = 1.0
    RIDGE_RANDOM_STATE = 42

    # LightGBM - Shallow depth and early stopping as per assessment
    LGBM_PARAMS = {
        'objective': 'regression',
        'metric': 'mae',
        'boosting_type': 'gbdt',
        'num_leaves': 15,
        'max_depth': 3,  # Shallow depth
        'learning_rate': 0.05,
        'n_estimators': 200,
        'min_child_samples': 20,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1,
        'random_state': 42,
        'verbose': -1
    }

    # Quantile Forecasting (Stretch goal)
    QUANTILES = [0.1, 0.5, 0.9]  # 10th, 50th (median), 90th percentiles

    # Energy Calibration (Stretch goal)
    CALIBRATION_WINDOW_DAYS = 3  # Days to use for daily energy calibration

    # Plotting
    PLOT_FIGSIZE = (14, 6)
    PLOT_DPI = 300

    # Logging
    LOG_FORMAT = '%(asctime)s - %(levelname)s - %(message)s'
    LOG_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'