import pandas as pd
import numpy as np
from datetime import datetime
import os

def load_local_data():
    """Load the downloaded ferry data from data folder"""
    # Check for the data file
    filepath = "data/Toronto Island Ferry Tickets.csv"
    
    if os.path.exists(filepath):
        print(f"? Loading data from: {filepath}")
        df = pd.read_csv(filepath)
        print(f"?? Found {len(df)} records")
        
        # Rename columns to match expected format
        if "timestamp_15m" in df.columns:
            df = df.rename(columns={
                "timestamp_15m": "Timestamp",
                "sales_count": "Sales Count", 
                "redemption_count": "Redemption Count"
            })
        elif "Timestamp" not in df.columns:
            # Find the date column
            for col in df.columns:
                if "time" in col.lower() or "date" in col.lower():
                    df = df.rename(columns={col: "Timestamp"})
                    break
        
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        
        # Ensure we have sales and redemption columns
        if "Sales Count" not in df.columns:
            for col in df.columns:
                if "sale" in col.lower():
                    df = df.rename(columns={col: "Sales Count"})
                    break
        
        if "Redemption Count" not in df.columns:
            for col in df.columns:
                if "redemption" in col.lower() or "redeem" in col.lower():
                    df = df.rename(columns={col: "Redemption Count"})
                    break
        
        # Make sure we have the required columns
        if "Sales Count" in df.columns and "Redemption Count" in df.columns:
            return df[["Timestamp", "Sales Count", "Redemption Count"]]
        else:
            print(f"?? Missing required columns. Available: {df.columns.tolist()}")
            return generate_sample_data()
            
    else:
        print(f"? File not found: {filepath}")
        print("Available files in data folder:")
        if os.path.exists("data"):
            for f in os.listdir("data"):
                print(f"   - {f}")
        return generate_sample_data()

def generate_sample_data(n_days=180):
    """Generate sample data if real data not found"""
    np.random.seed(42)
    start_date = datetime(2024, 1, 1)
    intervals = pd.date_range(start=start_date, periods=n_days * 96, freq="15min")
    df = pd.DataFrame({"Timestamp": intervals})
    hour = df["Timestamp"].dt.hour
    dayofweek = df["Timestamp"].dt.dayofweek
    month = df["Timestamp"].dt.month
    is_weekend = (dayofweek >= 5).astype(int)
    is_summer = ((month >= 6) & (month <= 8)).astype(int)
    base = 50 + 30 * np.sin(hour * np.pi / 12) + 40 * is_weekend + 60 * is_summer
    morning = np.exp(-((hour - 12) ** 2) / 20) * 80
    evening = np.exp(-((hour - 19) ** 2) / 15) * 100
    sales = (base + morning + evening + np.random.normal(0, 15, len(df))).astype(int)
    sales = np.maximum(sales, 0)
    redemption = np.maximum(sales + np.random.normal(0, 10, len(df)), 0).astype(int)
    df["Sales Count"] = sales
    df["Redemption Count"] = redemption
    print("?? Using generated sample data")
    return df

def create_features(df):
    """Create time series features"""
    df = df.copy()
    df["hour"] = df["Timestamp"].dt.hour
    df["dayofweek"] = df["Timestamp"].dt.dayofweek
    df["month"] = df["Timestamp"].dt.month
    df["weekend"] = (df["dayofweek"] >= 5).astype(int)
    for lag in [1, 2, 4, 8, 16, 32]:
        df[f"lag_{lag}"] = df["Redemption Count"].shift(lag)
    for window in [4, 8, 16]:
        df[f"rolling_mean_{window}"] = df["Redemption Count"].rolling(window).mean()
    return df.dropna()
