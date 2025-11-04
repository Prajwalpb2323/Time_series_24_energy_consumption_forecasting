"""
24-Hour Electricity Demand Forecasting - Main CLI
CORRECTED AND FINALIZED FOR ASSESSMENT SUBMISSION
"""

import argparse
import os
import sys
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from src.data_prep import DataPreparation
from src.features import FeatureEngineering
from src.models import ForecastModels
from src.utils import setup_logging, create_plots
from src.report_gen import generate_report
from config import Config


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='24-Hour Electricity Demand Forecasting - Fast-Track Assessment'
    )

    parser.add_argument('--city', type=str, default='Bareilly',
                        choices=['Bareilly', 'Mathura'],
                        help='City to forecast (default: Bareilly)')

    parser.add_argument('--history_window', type=int, default=7,
                        help='Number of days of historical data to use (default: 7)')

    parser.add_argument('--with_weather', type=lambda x: x.lower() == 'true',
                        default=True, help='Include weather features (default: true)')

    parser.add_argument('--make_plots', type=lambda x: x.lower() == 'true',
                        default=True, help='Generate plots (default: true)')

    parser.add_argument('--save_report', type=lambda x: x.lower() == 'true',
                        default=True, help='Generate text report (default: true)')

    parser.add_argument('--verbose', action='store_true',
                        help='Print detailed logs')

    parser.add_argument('--backtest_days', type=int, default=0,
                        help='Number of previous days to backtest (default: 0)')

    return parser.parse_args()


def main():
    """Main execution pipeline"""

    # ✅ FIX 1: Ensure all paths are relative to the script directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    args = parse_arguments()
    logger = setup_logging(args.verbose)

    logger.info("=" * 60)
    logger.info("24-HOUR ELECTRICITY DEMAND FORECASTING")
    logger.info("Fast-Track Assessment Solution")
    logger.info("=" * 60)
    logger.info(f"City: {args.city}")
    logger.info(f"History Window: {args.history_window} days")
    logger.info(f"Weather Features: {args.with_weather}")
    logger.info(f"Forecast Origin: {Config.FORECAST_ORIGIN}")
    logger.info("=" * 60)

    try:
        # Step 1: Data Preparation
        logger.info("\n[STEP 1/6] Data Preparation")
        logger.info("-" * 40)

        data_prep = DataPreparation(
            city=args.city,
            data_path=Config.DATA_PATH,
            history_days=args.history_window,
            forecast_origin=Config.FORECAST_ORIGIN
        )

        hourly_data = data_prep.prepare_data()
        logger.info(f"✓ Prepared {len(hourly_data)} hourly records")
        logger.info(f"✓ Date range: {hourly_data.index.min()} to {hourly_data.index.max()}")
        logger.info(f"✓ Gaps filled: {data_prep.gaps_filled}")
        logger.info(f"✓ Outliers capped: {data_prep.outliers_capped}")

        # Step 2: Weather Data (optional)
        weather_data = None
        if args.with_weather:
            logger.info("\n[STEP 2/6] Weather Data Fetching")
            logger.info("-" * 40)
            try:
                weather_data = data_prep.fetch_weather_data()
                if weather_data is not None:
                    logger.info(f"✓ Fetched weather data: {len(weather_data)} records")
                    logger.info(f"✓ Weather range: {weather_data.index.min()} to {weather_data.index.max()}")

                    # ✅ FIX 2: Save weather data for verification
                    weather_path = os.path.join(Config.ARTIFACTS_DIR, "fast_track", "weather_data.csv")
                    os.makedirs(os.path.dirname(weather_path), exist_ok=True)
                    weather_data.to_csv(weather_path)
                    logger.info(f"✓ Weather data saved: {weather_path}")

                else:
                    logger.warning("⚠ Weather data unavailable, proceeding without it")
            except Exception as e:
                logger.warning(f"⚠ Weather fetch failed: {e}")
                logger.warning("⚠ Proceeding without weather data")
        else:
            logger.info("\n[STEP 2/6] Weather Data - Skipped (as requested)")

        # Step 3: Feature Engineering
        logger.info("\n[STEP 3/6] Feature Engineering")
        logger.info("-" * 40)

        feature_eng = FeatureEngineering(hourly_data, weather_data)
        X_train, y_train, X_forecast = feature_eng.create_features()

        logger.info(f"✓ Training samples: {len(X_train)}")
        logger.info(f"✓ Features created: {len(X_train.columns)}")
        logger.info(f"✓ Feature list: {', '.join(list(X_train.columns)[:10])}...")

        # Step 4: Model Training and Forecasting
        logger.info("\n[STEP 4/6] Model Training & Forecasting")
        logger.info("-" * 40)

        models = ForecastModels(X_train, y_train, X_forecast, hourly_data)

        logger.info("Training models...")
        forecasts = models.train_and_forecast()

        logger.info(f"✓ Seasonal Naive forecast generated")
        logger.info(f"✓ Ridge Regression trained")
        logger.info(f"✓ LightGBM trained")

        best_forecast = models.get_best_forecast()

        # Step 5: Generate Outputs
        logger.info("\n[STEP 5/6] Generating Outputs")
        logger.info("-" * 40)

        os.makedirs(Config.ARTIFACTS_DIR, exist_ok=True)
        os.makedirs(Config.PLOTS_DIR, exist_ok=True)
        os.makedirs(Config.REPORTS_DIR, exist_ok=True)

        forecast_path = os.path.join(Config.ARTIFACTS_DIR, 'forecast_T_plus_24.csv')
        best_forecast.to_csv(forecast_path, index=False)
        logger.info(f"✓ Forecast saved: {forecast_path}")

        metrics_df = models.calculate_metrics()
        metrics_path = os.path.join(Config.ARTIFACTS_DIR, 'metrics.csv')
        metrics_df.to_csv(metrics_path, index=False)
        logger.info(f"✓ Metrics saved: {metrics_path}")

        logger.info("\nModel Performance Metrics:")
        logger.info(metrics_df.to_string(index=False))

        # Step 5.1: Plots
        if args.make_plots:
            logger.info("\nGenerating plots...")
            create_plots(hourly_data, forecasts, models, Config.PLOTS_DIR, args.city)
            logger.info(f"✓ Plots saved to: {Config.PLOTS_DIR}")

        # Step 6: Report Generation
        if args.save_report:
            logger.info("\n[STEP 6/6] Generating Report")
            logger.info("-" * 40)

            report_path = generate_report(
                city=args.city,
                metrics_df=metrics_df,
                data_prep=data_prep,
                feature_eng=feature_eng,
                models=models,
                with_weather=args.with_weather,
                output_dir=Config.REPORTS_DIR
            )
            logger.info(f"✓ Report generated: {report_path}")

        # Summary
        logger.info("\n" + "=" * 60)
        logger.info("EXECUTION COMPLETED SUCCESSFULLY")
        logger.info("=" * 60)
        logger.info(f"\nOutput Locations:")
        logger.info(f"  Artifacts: {Config.ARTIFACTS_DIR}")
        logger.info(f"  Plots: {Config.PLOTS_DIR}")
        if args.save_report:
            logger.info(f"  Report: {Config.REPORTS_DIR}")

        best_row = metrics_df.iloc[0]
        logger.info(f"\nBest Model: {best_row['Model']} | MAE={best_row['MAE']:.4f} | R²={best_row['R2']:.4f}")
        logger.info("\n" + "=" * 60)
        logger.info("Assessment deliverables ready for submission!")
        logger.info("=" * 60)

        return 0

    except Exception as e:
        logger.error(f"\n❌ ERROR: {str(e)}")
        if args.verbose:
            import traceback
            logger.error(traceback.format_exc())
        return 1


if __name__ == '__main__':
    sys.exit(main())
