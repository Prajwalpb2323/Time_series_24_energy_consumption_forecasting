"""Forecasting Models Module"""
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
import lightgbm as lgb
from config import Config

class ForecastModels:
    def __init__(self, X_train, y_train, X_forecast, historical_data):
        self.X_train = X_train
        self.y_train = y_train
        self.X_forecast = X_forecast
        self.historical_data = historical_data
        self.models = {}
        self.forecasts = {}
        self.forecast_timestamps = X_forecast.index

    def seasonal_naive_forecast(self):
        forecasts = []
        for timestamp in self.forecast_timestamps:
            previous_day = timestamp - pd.Timedelta(days=1)
            if previous_day in self.historical_data.index:
                forecast = self.historical_data.loc[previous_day, 'demand_kwh']
            else:
                idx = self.historical_data.index.get_indexer([previous_day], method='nearest')[0]
                forecast = self.historical_data.iloc[idx]['demand_kwh']
            forecasts.append(forecast)
        forecast_df = pd.DataFrame({'timestamp': self.forecast_timestamps, 'yhat': forecasts}).set_index('timestamp')
        self.forecasts['Seasonal_Naive'] = forecast_df
        return forecast_df

    def ridge_regression_forecast(self):
        model = Ridge(alpha=Config.RIDGE_ALPHA, random_state=Config.RIDGE_RANDOM_STATE)
        model.fit(self.X_train, self.y_train)
        predictions = model.predict(self.X_forecast)
        forecast_df = pd.DataFrame({'timestamp': self.forecast_timestamps, 'yhat': predictions}).set_index('timestamp')
        self.models['Ridge'] = model
        self.forecasts['Ridge'] = forecast_df
        return forecast_df

    def lightgbm_forecast(self):
        split_idx = int(len(self.X_train) * 0.8)
        X_tr, y_tr = self.X_train.iloc[:split_idx], self.y_train.iloc[:split_idx]
        X_val, y_val = self.X_train.iloc[split_idx:], self.y_train.iloc[split_idx:]
        model = lgb.LGBMRegressor(**Config.LGBM_PARAMS)
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], eval_metric='mae')
        predictions = model.predict(self.X_forecast)
        forecast_df = pd.DataFrame({'timestamp': self.forecast_timestamps, 'yhat': predictions}).set_index('timestamp')
        self.models['LightGBM'] = model
        self.forecasts['LightGBM'] = forecast_df
        return forecast_df

    def train_and_forecast(self):
        self.seasonal_naive_forecast()
        self.ridge_regression_forecast()
        self.lightgbm_forecast()
        self.generate_quantile_forecasts()
        return self.forecasts

    def generate_quantile_forecasts(self):
        model = self.models.get('Ridge')
        if model is None:
            return
        train_predictions = model.predict(self.X_train)
        residuals = self.y_train - train_predictions
        quantile_values = {}
        for q in Config.QUANTILES:
            quantile_values[q] = np.quantile(residuals, q)
        best_forecast = self.forecasts['Ridge'].copy()
        for q in Config.QUANTILES:
            q_label = f'y_p{int(q*100)}'
            best_forecast[q_label] = best_forecast['yhat'] + quantile_values[q]
        best_forecast = self.apply_daily_calibration(best_forecast)
        self.forecasts['Ridge_with_Quantiles'] = best_forecast
        return best_forecast

    def apply_daily_calibration(self, forecast_df):
        recent_data = self.historical_data.tail(24 * Config.CALIBRATION_WINDOW_DAYS)
        daily_totals = recent_data.groupby(recent_data.index.date)['demand_kwh'].sum()
        avg_daily_total = daily_totals.mean()
        forecast_total = forecast_df['yhat'].sum()
        if forecast_total > 0:
            calibration_factor = avg_daily_total / forecast_total
            for col in forecast_df.columns:
                if col.startswith('y'):
                    forecast_df[col] = forecast_df[col] * calibration_factor
        return forecast_df

    def get_best_forecast(self):
        if 'Ridge_with_Quantiles' in self.forecasts:
            df = self.forecasts['Ridge_with_Quantiles'].copy()
        elif 'LightGBM' in self.forecasts:
            df = self.forecasts['LightGBM'].copy()
        else:
            df = self.forecasts['Ridge'].copy()
        df = df.reset_index()
        df = df.rename(columns={'index': 'timestamp'})
        return df

    def calculate_metrics(self):
        metrics_list = []
        for model_name in ['Seasonal_Naive', 'Ridge', 'LightGBM']:
            if model_name not in self.models and model_name not in self.forecasts:
                continue
            if model_name == 'Seasonal_Naive':
                predictions = []
                for timestamp in self.y_train.index:
                    prev_day = timestamp - pd.Timedelta(days=1)
                    if prev_day in self.historical_data.index:
                        pred = self.historical_data.loc[prev_day, 'demand_kwh']
                    else:
                        pred = self.y_train.mean()
                    predictions.append(pred)
                y_pred = np.array(predictions)
            else:
                model = self.models[model_name]
                y_pred = model.predict(self.X_train)
            y_true = self.y_train.values
            mae = mean_absolute_error(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            wape = np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true))
            smape = np.mean(200 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred)))
            metrics_list.append({'Model': model_name, 'MAE': mae, 'RMSE': rmse, 'WAPE': wape, 'sMAPE': smape / 100, 'R2': 1 - (np.sum((y_true - y_pred)**2) / np.sum((y_true - y_true.mean())**2))})
        metrics_df = pd.DataFrame(metrics_list)
        metrics_df = metrics_df.sort_values('MAE')
        return metrics_df

    def get_feature_importance(self, top_n=10):
        if 'LightGBM' not in self.models:
            return None
        model = self.models['LightGBM']
        importance_df = pd.DataFrame({'feature': self.X_train.columns, 'importance': model.feature_importances_}).sort_values('importance', ascending=False).head(top_n)
        return importance_df