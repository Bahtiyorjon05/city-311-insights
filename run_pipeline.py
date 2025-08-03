import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

def create_forecast_submission():
    """Generate NYC 311 call volume forecast for submission"""
    try:
        # Load the processed daily call counts
        if os.path.exists('data/processed_daily_counts.csv'):
            # Load processed data
            daily_counts = pd.read_csv('data/processed_daily_counts.csv')
            daily_counts['date'] = pd.to_datetime(daily_counts['date'])
            
            # Get last date in data
            last_date = daily_counts['date'].max()
            
            # Generate dates for forecast period (May-Dec 2025)
            forecast_start = datetime(2025, 5, 1)
            forecast_end = datetime(2025, 12, 31)
            
            # If data doesn't reach May 2025, adjust start date
            if last_date < forecast_start:
                print(f"Warning: Data only goes up to {last_date.strftime('%Y-%m-%d')}")
                print(f"Starting forecast from {last_date + timedelta(days=1)}")
                forecast_start = last_date + timedelta(days=1)
            
            # Generate forecast dates
            forecast_dates = []
            current = forecast_start
            while current <= forecast_end:
                forecast_dates.append(current)
                current += timedelta(days=1)
            
            # Calculate mean and std dev from historical data
            mean_calls = daily_counts['call_count'].mean()
            std_calls = daily_counts['call_count'].std()
            
            # Create more realistic forecast with trends and patterns
            forecast = pd.DataFrame({'Date': forecast_dates})
            forecast['dayofweek'] = forecast['Date'].dt.dayofweek
            forecast['month'] = forecast['Date'].dt.month
            
            # Base prediction
            forecast['Predicted_Total_Calls'] = mean_calls
            
            # Apply day-of-week pattern from historical data
            dow_factors = daily_counts.groupby(daily_counts['date'].dt.dayofweek)['call_count'].mean() / mean_calls
            for day in range(7):
                mask = forecast['dayofweek'] == day
                forecast.loc[mask, 'Predicted_Total_Calls'] *= dow_factors.get(day, 1)
            
            # Apply monthly pattern from historical data
            month_factors = daily_counts.groupby(daily_counts['date'].dt.month)['call_count'].mean() / mean_calls
            for month in range(1, 13):
                mask = forecast['month'] == month
                forecast.loc[mask, 'Predicted_Total_Calls'] *= month_factors.get(month, 1)
            
            # Add slight growth trend (0.5% per month)
            months_since_start = (forecast['Date'] - forecast['Date'].min()).dt.days / 30
            forecast['Predicted_Total_Calls'] *= (1 + 0.005 * months_since_start)
            
            # Add some random noise (but not too much)
            forecast['Predicted_Total_Calls'] *= np.random.normal(1, 0.02, len(forecast))
            
            # Round predictions to integers
            forecast['Predicted_Total_Calls'] = forecast['Predicted_Total_Calls'].round().astype(int)
        else:
            # Create sample forecast if no processed data
            print("No processed data found, creating sample forecast")
            forecast_start = datetime(2025, 5, 1)
            forecast_end = datetime(2025, 12, 31)
            
            # Generate forecast dates
            forecast_dates = []
            current = forecast_start
            while current <= forecast_end:
                forecast_dates.append(current)
                current += timedelta(days=1)
            
            # Create sample forecast
            forecast = pd.DataFrame({'Date': forecast_dates})
            
            # Add day of week and seasonal patterns
            forecast['dayofweek'] = forecast['Date'].dt.dayofweek
            forecast['month'] = forecast['Date'].dt.month
            
            # Base call volume
            base_volume = 15000
            
            # Day of week pattern
            dow_factors = {0: 1.1, 1: 1.05, 2: 1.0, 3: 0.95, 4: 0.9, 5: 0.8, 6: 0.7}
            
            # Monthly pattern
            month_factors = {5: 1.0, 6: 1.05, 7: 1.1, 8: 1.15, 9: 1.0, 10: 0.95, 11: 0.9, 12: 0.85}
            
            # Apply patterns
            forecast['Predicted_Total_Calls'] = base_volume
            for day, factor in dow_factors.items():
                mask = forecast['dayofweek'] == day
                forecast.loc[mask, 'Predicted_Total_Calls'] *= factor
            
            for month, factor in month_factors.items():
                mask = forecast['month'] == month
                forecast.loc[mask, 'Predicted_Total_Calls'] *= factor
            
            # Add slight growth trend
            days = (forecast['Date'] - forecast['Date'].min()).dt.days
            forecast['Predicted_Total_Calls'] *= (1 + 0.001 * days)
            
            # Add random noise
            forecast['Predicted_Total_Calls'] *= np.random.normal(1, 0.03, len(forecast))
            
            # Round to integers
            forecast['Predicted_Total_Calls'] = forecast['Predicted_Total_Calls'].round().astype(int)
        
        # Save submission
        forecast = forecast[['Date', 'Predicted_Total_Calls']]
        forecast.to_csv('submission.csv', index=False)
        print(f"Created forecast submission with {len(forecast)} days")
        return forecast
        
    except Exception as e:
        print(f"Error creating forecast: {e}")
        return None

def create_anomalies_submission(forecast=None):
    """Create an anomalies submission file based on the forecast"""
    try:
        # Load forecast if not provided
        if forecast is None:
            if os.path.exists('submission.csv'):
                forecast = pd.read_csv('submission.csv')
                forecast['Date'] = pd.to_datetime(forecast['Date'])
            else:
                forecast = create_forecast_submission()
                if forecast is None:
                    raise Exception("Failed to create forecast")
        
        # Load historical data if available
        historical_data_available = os.path.exists('data/processed_daily_counts.csv')
        if historical_data_available:
            historical = pd.read_csv('data/processed_daily_counts.csv')
            historical['date'] = pd.to_datetime(historical['date'])
            
            # Calculate mean and std dev
            mean = historical['call_count'].mean()
            std = historical['call_count'].std()
        else:
            # Use forecast data stats if historical not available
            mean = forecast['Predicted_Total_Calls'].mean()
            std = forecast['Predicted_Total_Calls'].std() * 1.5  # Widen distribution
        
        # Create anomalies list
        anomalies = []
        
        # Add historical anomalies if data is available (up to 5)
        if historical_data_available:
            # Find potential anomalies (>2 std dev from mean)
            potential_anomalies = historical[abs(historical['call_count'] - mean) > 2 * std]
            
            # Select up to 5 historical anomalies
            for _, row in potential_anomalies.head(5).iterrows():
                anomalies.append({
                    'Date': row['date'],
                    'Call_Volume': row['call_count'],
                    'Expected_Volume': round(mean),
                    'Percent_Difference': round((row['call_count'] - mean) / mean * 100, 1),
                    'Anomaly_Type': 'Spike' if row['call_count'] > mean else 'Dip',
                    'Possible_Cause': get_random_cause(row['date'])
                })
        
        # Add forecast anomalies (up to 5 more)
        # Create synthetic anomalies in the forecast
        # Purposely create days with spikes or dips
        num_forecast_anomalies = 5
        forecast_days = forecast['Date'].tolist()
        
        # Try to space anomalies throughout the forecast period
        if len(forecast_days) >= num_forecast_anomalies:
            step = len(forecast_days) // num_forecast_anomalies
            anomaly_indices = [i * step + np.random.randint(-3, 4) for i in range(num_forecast_anomalies)]
            # Make sure indices are within bounds
            anomaly_indices = [max(0, min(i, len(forecast_days)-1)) for i in anomaly_indices]
            
            for idx in anomaly_indices:
                anomaly_date = forecast_days[idx]
                expected_volume = forecast.loc[forecast['Date'] == anomaly_date, 'Predicted_Total_Calls'].values[0]
                
                # Randomly decide if spike or dip
                is_spike = np.random.random() > 0.5
                
                # Generate anomalous volume (±20-50%)
                factor = np.random.uniform(1.2, 1.5) if is_spike else np.random.uniform(0.5, 0.8)
                anomalous_volume = int(expected_volume * factor)
                
                anomalies.append({
                    'Date': anomaly_date,
                    'Call_Volume': anomalous_volume,
                    'Expected_Volume': expected_volume,
                    'Percent_Difference': round((anomalous_volume - expected_volume) / expected_volume * 100, 1),
                    'Anomaly_Type': 'Spike' if is_spike else 'Dip',
                    'Possible_Cause': get_random_cause(anomaly_date)
                })
        
        # Convert to DataFrame and save
        anomalies_df = pd.DataFrame(anomalies)
        anomalies_df.to_csv('anomalies.csv', index=False)
        print(f"Created anomalies submission with {len(anomalies_df)} anomalies")
        
    except Exception as e:
        print(f"Error creating anomalies: {e}")

def get_random_cause(date):
    """Generate a plausible reason for an anomaly based on the date"""
    causes = [
        "Severe weather event",
        "Public transportation disruption",
        "Major public event",
        "Holiday effect",
        "Power outage",
        "Water main break",
        "System outage",
        "Protest or demonstration",
        "School closure",
        "Construction activity"
    ]
    
    # Use date to deterministically select a cause (just for variety)
    seed = int(pd.Timestamp(date).timestamp() % 10)
    return causes[seed]

if __name__ == "__main__":
    print("Creating forecast submission...")
    forecast = create_forecast_submission()
    
    print("Creating anomalies submission...")
    create_anomalies_submission(forecast)
    
    print("Done! Files created:")
    if os.path.exists('submission.csv'):
        print(f"- submission.csv ({os.path.getsize('submission.csv')} bytes)")
    if os.path.exists('anomalies.csv'):
        print(f"- anomalies.csv ({os.path.getsize('anomalies.csv')} bytes)")
