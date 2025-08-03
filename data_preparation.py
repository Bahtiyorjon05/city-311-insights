import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os
warnings.filterwarnings('ignore')

# Check if data exists
data_path = 'data/train.csv'
print(f"Loading NYC 311 data from {os.path.abspath(data_path)}")
if os.path.exists(data_path):
    print(f"Data file found: {os.path.getsize(data_path) / (1024*1024):.2f} MB")
else:
    print(f"ERROR: NYC 311 dataset not found at {os.path.abspath(data_path)}")
    print("Please ensure the train.csv file is in the data directory")
    exit(1)

# Load data
print("Loading data...")
try:
    train_data = pd.read_csv(data_path)
    print(f"Successfully loaded {len(train_data)} rows")
except Exception as e:
    print(f"Error loading data: {e}")
    exit(1)

# Display basic information
print("\nTraining data shape:", train_data.shape)
print("\nTraining data sample:")
print(train_data.head())

# Find the date column - could be 'Created Date', 'created_date', 'Creation Date', etc.
date_columns = [col for col in train_data.columns if 'date' in col.lower() or 'creat' in col.lower()]
if date_columns:
    date_column = date_columns[0]
    print(f"Found date column: {date_column}")
else:
    print("ERROR: Could not find a date column")
    exit(1)

# Convert date columns to datetime
print(f"Converting {date_column} to datetime")
train_data[date_column] = pd.to_datetime(train_data[date_column], errors='coerce')

# Drop rows with invalid dates
invalid_dates = train_data[date_column].isna().sum()
if invalid_dates > 0:
    print(f"Dropping {invalid_dates} rows with invalid dates")
    train_data = train_data.dropna(subset=[date_column])

# Feature engineering
print("\nPerforming feature engineering...")

# Extract temporal features
train_data['date'] = train_data[date_column].dt.date
train_data['year'] = train_data[date_column].dt.year
train_data['month'] = train_data[date_column].dt.month
train_data['day'] = train_data[date_column].dt.day
train_data['dayofweek'] = train_data[date_column].dt.dayofweek
train_data['is_weekend'] = train_data['dayofweek'].isin([5, 6]).astype(int)

# Aggregate data by date
daily_counts = train_data.groupby('date').size().reset_index(name='call_count')
daily_counts['date'] = pd.to_datetime(daily_counts['date'])

# Add temporal features to daily counts
daily_counts['year'] = daily_counts['date'].dt.year
daily_counts['month'] = daily_counts['date'].dt.month
daily_counts['day'] = daily_counts['date'].dt.day
daily_counts['dayofweek'] = daily_counts['date'].dt.dayofweek
daily_counts['is_weekend'] = daily_counts['dayofweek'].isin([5, 6]).astype(int)

# Add lag features (previous day, previous week)
daily_counts['lag_1d'] = daily_counts['call_count'].shift(1)
daily_counts['lag_7d'] = daily_counts['call_count'].shift(7)
daily_counts['rolling_mean_7d'] = daily_counts['call_count'].rolling(window=7).mean()

# Load any additional features if available
try:
    additional_features = pd.read_csv('data/additional_features.csv')
    additional_features['date'] = pd.to_datetime(additional_features['date'])
    # Merge with daily counts
    daily_counts = daily_counts.merge(additional_features, on='date', how='left')
    print("Additional features loaded and merged.")
except FileNotFoundError:
    print("No additional_features.csv found. Proceeding without additional features.")

# Save processed data
daily_counts.to_csv('data/processed_daily_counts.csv', index=False)
print("\nProcessed data saved to data/processed_daily_counts.csv")
print("\nFeature engineering complete!")

# Visualize the time series
plt.figure(figsize=(15, 7))
plt.plot(daily_counts['date'], daily_counts['call_count'])
plt.title('NYC 311 Daily Call Volume')
plt.xlabel('Date')
plt.ylabel('Number of Calls')
plt.grid(True)
plt.savefig('data/daily_call_volume.png')
plt.close()

print("\nData preparation complete. Ready for modeling.")
