import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from datetime import datetime, timedelta
import pickle
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Load processed data
print("Loading processed data...")
daily_counts = pd.read_csv('data/processed_daily_counts.csv')
daily_counts['date'] = pd.to_datetime(daily_counts['date'])

# Define training period (up to April 30, 2025)
train_end_date = '2025-04-30'
train_data = daily_counts[daily_counts['date'] <= train_end_date].copy()

print(f"Training data shape: {train_data.shape}")

# Prepare features and target
features = ['year', 'month', 'day', 'dayofweek', 'is_weekend', 
            'lag_1d', 'lag_7d', 'rolling_mean_7d']
            
# Add any additional features that might be available
for col in train_data.columns:
    if col not in ['date', 'call_count'] + features:
        if train_data[col].dtype in [np.int64, np.float64]:
            features.append(col)

# Drop rows with NaN values (created from lag features)
train_data_clean = train_data.dropna(subset=features).copy()

X_train = train_data_clean[features]
y_train = train_data_clean['call_count']

print(f"Features used for training: {features}")
print(f"Training data shape after removing NAs: {X_train.shape}")

# Define and train models
print("\nTraining models...")

# 1. XGBoost
print("Training XGBoost model...")
xgb_model = xgb.XGBRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=7,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

xgb_model.fit(X_train, y_train)

# 2. Random Forest
print("Training Random Forest model...")
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

# Time series cross-validation for model selection
print("\nPerforming time-series cross-validation...")
tscv = TimeSeriesSplit(n_splits=5)

# Prepare a validation set for final model selection
val_size = 30  # Use 30 days for validation
val_data = train_data_clean.iloc[-val_size:].copy()
train_data_final = train_data_clean.iloc[:-val_size].copy()

X_train_final = train_data_final[features]
y_train_final = train_data_final['call_count']
X_val = val_data[features]
y_val = val_data['call_count']

# Train models on final training set
xgb_model.fit(X_train_final, y_train_final)
rf_model.fit(X_train_final, y_train_final)

# Evaluate on validation set
xgb_preds = xgb_model.predict(X_val)
rf_preds = rf_model.predict(X_val)

xgb_rmse = mean_squared_error(y_val, xgb_preds, squared=False)
rf_rmse = mean_squared_error(y_val, rf_preds, squared=False)

xgb_mape = mean_absolute_percentage_error(y_val, xgb_preds)
rf_mape = mean_absolute_percentage_error(y_val, rf_preds)

print(f"XGBoost RMSE: {xgb_rmse:.2f}")
print(f"Random Forest RMSE: {rf_rmse:.2f}")
print(f"XGBoost MAPE: {xgb_mape:.4f}")
print(f"Random Forest MAPE: {rf_mape:.4f}")

# Select the best model based on RMSE
if xgb_rmse <= rf_rmse:
    best_model = xgb_model
    print("\nXGBoost selected as the best model.")
else:
    best_model = rf_model
    print("\nRandom Forest selected as the best model.")

# Retrain the best model on all training data
best_model.fit(X_train, y_train)

# Save the model
print("\nSaving the best model...")
with open('best_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

print(f"Best model saved as 'best_model.pkl'")

# Generate predictions for the forecast period (May 1, 2025 to August 1, 2025)
forecast_start = datetime.strptime(train_end_date, '%Y-%m-%d') + timedelta(days=1)
forecast_end = datetime(2025, 8, 1)
dates = pd.date_range(start=forecast_start, end=forecast_end)

# Prepare forecast dataframe
forecast_df = pd.DataFrame(dates, columns=['date'])
forecast_df['year'] = forecast_df['date'].dt.year
forecast_df['month'] = forecast_df['date'].dt.month
forecast_df['day'] = forecast_df['date'].dt.day
forecast_df['dayofweek'] = forecast_df['date'].dt.dayofweek
forecast_df['is_weekend'] = forecast_df['dayofweek'].isin([5, 6]).astype(int)

# Append to historical data for generating lag features
forecast_data = pd.concat([daily_counts, forecast_df[['date', 'year', 'month', 'day', 'dayofweek', 'is_weekend']]])
forecast_data['call_count'] = forecast_data['call_count'].fillna(0)  # Placeholder values

# Generate lag features for the forecast period
for i in range(len(forecast_df)):
    curr_date = forecast_df.iloc[i]['date']
    curr_idx = forecast_data[forecast_data['date'] == curr_date].index[0]
    
    # Previous day
    prev_date_idx = forecast_data[forecast_data['date'] == curr_date - timedelta(days=1)].index
    if len(prev_date_idx) > 0:
        forecast_data.loc[curr_idx, 'lag_1d'] = forecast_data.loc[prev_date_idx[0], 'call_count']
    
    # Previous week
    prev_week_idx = forecast_data[forecast_data['date'] == curr_date - timedelta(days=7)].index
    if len(prev_week_idx) > 0:
        forecast_data.loc[curr_idx, 'lag_7d'] = forecast_data.loc[prev_week_idx[0], 'call_count']
    
    # 7-day rolling average
    past_week_indices = []
    for j in range(1, 8):
        past_day_idx = forecast_data[forecast_data['date'] == curr_date - timedelta(days=j)].index
        if len(past_day_idx) > 0:
            past_week_indices.append(past_day_idx[0])
    
    if past_week_indices:
        forecast_data.loc[curr_idx, 'rolling_mean_7d'] = forecast_data.loc[past_week_indices, 'call_count'].mean()

# Get forecast period data
forecast_data = forecast_data[forecast_data['date'] >= forecast_start].copy()

# Fill any missing lag features with appropriate values
if 'lag_1d' in features and 'lag_1d' not in forecast_data.columns:
    forecast_data['lag_1d'] = forecast_data['call_count'].shift(1)
    
if 'lag_7d' in features and 'lag_7d' not in forecast_data.columns:
    forecast_data['lag_7d'] = forecast_data['call_count'].shift(7)
    
if 'rolling_mean_7d' in features and 'rolling_mean_7d' not in forecast_data.columns:
    forecast_data['rolling_mean_7d'] = forecast_data['call_count'].rolling(window=7).mean()

# Forward fill to handle any remaining NAs in lag features
forecast_data = forecast_data.fillna(method='ffill')

# Make predictions iteratively
predicted_calls = []
dates = []

for i in range(len(forecast_data)):
    row = forecast_data.iloc[i]
    feature_values = row[features].values.reshape(1, -1)
    
    # Predict and update
    pred = int(round(best_model.predict(feature_values)[0]))
    predicted_calls.append(pred)
    dates.append(row['date'])
    
    # Update forecast_data with the prediction for future iterations
    forecast_data.loc[forecast_data.index[i], 'call_count'] = pred
    
    # If needed, recalculate rolling features
    if i >= 6:  # After a week
        forecast_data.loc[forecast_data.index[i], 'rolling_mean_7d'] = forecast_data.loc[forecast_data.index[i-7:i], 'call_count'].mean()

# Create submission dataframe
submission_df = pd.DataFrame({
    'Date': [d.strftime('%Y-%m-%d') for d in dates],
    'Predicted_Total_Calls': predicted_calls
})

# Save submission
submission_df.to_csv('submission.csv', index=False)
print("\nSubmission file created: 'submission.csv'")

# Plot forecast
plt.figure(figsize=(15, 7))
historical = daily_counts[['date', 'call_count']]
historical_dates = historical['date']
historical_calls = historical['call_count']

plt.plot(historical_dates, historical_calls, label='Historical', color='blue')
plt.plot(dates, predicted_calls, label='Forecast', color='red')
plt.axvline(x=forecast_start, color='black', linestyle='--')
plt.title('NYC 311 Call Volume: Historical and Forecast')
plt.xlabel('Date')
plt.ylabel('Number of Calls')
plt.legend()
plt.grid(True)
plt.savefig('data/forecast.png')
plt.close()

print("\nTraining and forecasting complete!")
