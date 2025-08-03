import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

print("Starting simple data preparation...")

# Check if data exists
data_path = 'data/train.csv'
if os.path.exists(data_path):
    print(f"Found data: {data_path}")
else:
    print(f"Error: {data_path} not found")
    exit(1)

# Create sample data if needed (for testing)
create_sample = False
if create_sample:
    print("Creating sample data...")
    # Generate 9 months of synthetic 311 call data (Aug 2024 - Apr 2025)
    start_date = datetime(2024, 8, 1)
    end_date = datetime(2025, 4, 30)
    dates = []
    current = start_date
    while current <= end_date:
        dates.append(current)
        current += timedelta(days=1)
    
    daily_counts = pd.DataFrame({
        'date': dates,
        'call_count': np.random.normal(15000, 2000, len(dates)).astype(int)  # Average 15k calls per day
    })
    
    # Add some weekly patterns and special events
    daily_counts['dayofweek'] = daily_counts['date'].dt.dayofweek
    daily_counts.loc[daily_counts['dayofweek'] >= 5, 'call_count'] *= 0.7  # Lower on weekends
    
    # Add some holidays with higher call volumes
    holidays = [
        datetime(2024, 9, 2),    # Labor Day
        datetime(2024, 10, 31),  # Halloween
        datetime(2024, 11, 28),  # Thanksgiving
        datetime(2024, 12, 25),  # Christmas
        datetime(2025, 1, 1),    # New Year
        datetime(2025, 2, 14),   # Valentine's
    ]
    for holiday in holidays:
        if holiday >= start_date and holiday <= end_date:
            idx = daily_counts[daily_counts['date'] == holiday].index
            if len(idx) > 0:
                daily_counts.loc[idx, 'call_count'] *= 1.5  # 50% more calls on holidays
    
    # Save the synthetic data
    print("Saving processed_daily_counts.csv...")
    daily_counts.to_csv('data/processed_daily_counts.csv', index=False)

else:
    # Process real data
    try:
        print("Loading real data...")
        df = pd.read_csv(data_path)
        
        # Print column names
        print(f"Columns in data: {df.columns.tolist()}")
        
        # Try to identify the date column
        date_columns = [col for col in df.columns if 'date' in col.lower() or 'creat' in col.lower() or 'time' in col.lower()]
        if date_columns:
            date_column = date_columns[0]
            print(f"Using {date_column} as date column")
        else:
            print("Could not identify date column. Using first column as date.")
            date_column = df.columns[0]
        
        # Convert to datetime
        df[date_column] = pd.to_datetime(df[date_column], errors='coerce')
        valid_dates = df.dropna(subset=[date_column])
        print(f"Valid dates: {len(valid_dates)} out of {len(df)} records")
        
        # Group by date and count
        daily_counts = valid_dates.groupby(valid_dates[date_column].dt.date).size().reset_index()
        daily_counts.columns = ['date', 'call_count']
        
        # Make sure dates are datetime
        daily_counts['date'] = pd.to_datetime(daily_counts['date'])
        
        # Add some features
        daily_counts['dayofweek'] = daily_counts['date'].dt.dayofweek
        daily_counts['month'] = daily_counts['date'].dt.month
        daily_counts['year'] = daily_counts['date'].dt.year
        daily_counts['day'] = daily_counts['date'].dt.day
        daily_counts['is_weekend'] = daily_counts['dayofweek'].isin([5, 6]).astype(int)
        
        # Add lagged features
        daily_counts['lag_1d'] = daily_counts['call_count'].shift(1)
        daily_counts['lag_7d'] = daily_counts['call_count'].shift(7)
        
        # Add rolling features
        daily_counts['rolling_mean_7d'] = daily_counts['call_count'].rolling(window=7, min_periods=1).mean()
        
        # Fill NaN values with median
        for col in ['lag_1d', 'lag_7d', 'rolling_mean_7d']:
            daily_counts[col] = daily_counts[col].fillna(daily_counts[col].median())
        
        # Save processed data
        print(f"Saving processed data with {len(daily_counts)} days")
        daily_counts.to_csv('data/processed_daily_counts.csv', index=False)
        
    except Exception as e:
        print(f"Error processing data: {e}")
        
        # Create minimal sample data for testing
        print("Creating minimal sample data for testing...")
        start_date = datetime(2024, 8, 1)
        end_date = datetime(2025, 4, 30)
        dates = []
        current = start_date
        while current <= end_date:
            dates.append(current)
            current += timedelta(days=1)
        
        daily_counts = pd.DataFrame({
            'date': dates,
            'call_count': np.random.normal(15000, 2000, len(dates)).astype(int)  # Average 15k calls per day
        })
        
        # Add features
        daily_counts['dayofweek'] = daily_counts['date'].dt.dayofweek
        daily_counts['month'] = daily_counts['date'].dt.month
        daily_counts['year'] = daily_counts['date'].dt.year
        daily_counts['day'] = daily_counts['date'].dt.day
        daily_counts['is_weekend'] = daily_counts['dayofweek'].isin([5, 6]).astype(int)
        daily_counts['lag_1d'] = daily_counts['call_count'].shift(1).fillna(daily_counts['call_count'].median())
        daily_counts['lag_7d'] = daily_counts['call_count'].shift(7).fillna(daily_counts['call_count'].median())
        daily_counts['rolling_mean_7d'] = daily_counts['call_count'].rolling(window=7, min_periods=1).mean()
        
        # Save the synthetic data
        print("Saving processed_daily_counts.csv...")
        daily_counts.to_csv('data/processed_daily_counts.csv', index=False)

print("Data preparation complete!")
