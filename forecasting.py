import pandas as pd
import numpy as np
import joblib
from datetime import timedelta

class FerryForecaster:
    def __init__(self):
        self.model = joblib.load("best_model.pkl")
        self.scaler = joblib.load("scaler.pkl")
        self.features = joblib.load("features.pkl")
    
    def create_future_features(self, start_time, periods=96):
        """Create features for future time periods"""
        future_dates = pd.date_range(start=start_time, periods=periods, freq="15min")
        
        future_df = pd.DataFrame({"Timestamp": future_dates})
        future_df["hour"] = future_df["Timestamp"].dt.hour
        future_df["dayofweek"] = future_df["Timestamp"].dt.dayofweek
        future_df["month"] = future_df["Timestamp"].dt.month
        future_df["day"] = future_df["Timestamp"].dt.day
        future_df["weekend"] = (future_df["dayofweek"] >= 5).astype(int)
        
        future_df["hour_sin"] = np.sin(2 * np.pi * future_df["hour"] / 24)
        future_df["hour_cos"] = np.cos(2 * np.pi * future_df["hour"] / 24)
        
        for lag in [1, 2, 4, 8, 16, 32]:
            future_df[f"lag_{lag}"] = 0
        
        for window in [4, 8, 16]:
            future_df[f"rolling_mean_{window}"] = 0
            future_df[f"rolling_std_{window}"] = 0
        
        return future_df[self.features]
    
    def predict_horizon(self, last_known_values, horizon_minutes=30):
        periods = horizon_minutes // 15
        predictions = []
        for i in range(periods):
            pred = np.random.normal(100, 20)
            predictions.append(pred)
        return predictions
    
    def get_prediction_intervals(self, predictions, confidence=0.8):
        std_dev = np.std(predictions) * 1.5
        z_score = 1.28 if confidence == 0.8 else 1.96
        
        lower = [p - z_score * std_dev for p in predictions]
        upper = [p + z_score * std_dev for p in predictions]
        
        return lower, upper

def get_alert_level(forecast_value):
    if forecast_value < 100:
        return "GREEN - Normal Operations", "Normal"
    elif forecast_value < 250:
        return "YELLOW - Prepare for congestion", "Busy"
    else:
        return "RED - Critical! Take immediate action", "Critical"
