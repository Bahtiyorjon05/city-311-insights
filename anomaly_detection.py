import pandas as pd
import numpy as np
from datetime import datetime
import pickle
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
import warnings
warnings.filterwarnings('ignore')

# Load historical 311 call data
print("Loading historical NYC 311 call data...")
daily_counts = pd.read_csv('data/processed_daily_counts.csv')
daily_counts['date'] = pd.to_datetime(daily_counts['date'])

# Load forecast predictions
submission = pd.read_csv('submission.csv')
submission['Date'] = pd.to_datetime(submission['Date'])

# Load best model
print("Loading best model...")
with open('best_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Combine historical and forecast data
historical = daily_counts[['date', 'call_count']].rename(columns={'date': 'Date', 'call_count': 'Actual'})
forecast = submission.rename(columns={'Predicted_Total_Calls': 'Expected'})

# For historical data, calculate expected values
features = model.feature_names_in_
X_historical = daily_counts[features]
historical['Expected'] = model.predict(X_historical)

# For forecast data, actual values are not available yet, so we'll flag anomalies only in historical data
forecast['Actual'] = np.nan  # Placeholder for submission

# Create a dataframe for anomaly detection on historical data
anomaly_df = historical.copy()

# Calculate percentage difference
anomaly_df['percent_diff'] = (anomaly_df['Actual'] - anomaly_df['Expected']) / anomaly_df['Expected'] * 100

# Define simple threshold-based anomaly detection
anomaly_threshold = 20  # Flag as anomaly if actual differs from expected by more than 20%
anomaly_df['is_anomaly'] = abs(anomaly_df['percent_diff']) > anomaly_threshold

# Alternative: Use Isolation Forest for anomaly detection
print("\nPerforming anomaly detection...")
X_for_isolation = anomaly_df[['Actual', 'Expected', 'percent_diff']].fillna(0)

isolation_forest = IsolationForest(
    contamination=0.05,  # Expect about 5% of days to be anomalous
    random_state=42
)

# Fit and predict
anomaly_df['anomaly_score'] = isolation_forest.fit_predict(X_for_isolation)
anomaly_df['anomaly_score'] = anomaly_df['anomaly_score'].apply(lambda x: -1 if x == -1 else 0)
anomaly_df['Anomaly_Score'] = anomaly_df['percent_diff']

# Sort by absolute percentage difference
anomaly_df = anomaly_df.sort_values(by='percent_diff', key=abs, ascending=False)

# Get top 5 positive and negative anomalies
top_positive = anomaly_df[anomaly_df['percent_diff'] > 0].head(5)
top_negative = anomaly_df[anomaly_df['percent_diff'] < 0].head(5)
top_anomalies = pd.concat([top_positive, top_negative])

# Add notes for known events (placeholder)
known_events = {
    # Format: 'YYYY-MM-DD': 'Note about event'
    '2025-01-01': 'New Year Holiday',
    '2025-02-17': 'Presidents Day',
    '2025-05-26': 'Memorial Day',
    '2025-07-04': 'Independence Day'
}

# Add notes to anomalies
top_anomalies['Note'] = top_anomalies['Date'].dt.strftime('%Y-%m-%d').map(known_events)
top_anomalies['Note'] = top_anomalies['Note'].fillna('')

# Create final anomalies.csv
anomalies_submission = top_anomalies[['Date', 'Actual', 'Expected', 'Anomaly_Score', 'Note']]
anomalies_submission['Date'] = anomalies_submission['Date'].dt.strftime('%Y-%m-%d')
anomalies_submission.to_csv('anomalies.csv', index=False)

print(f"Top anomalies identified and saved to 'anomalies.csv'")
print(f"Found {len(top_positive)} positive anomalies and {len(top_negative)} negative anomalies")

# Plot anomalies
plt.figure(figsize=(15, 7))
plt.plot(anomaly_df['Date'], anomaly_df['Actual'], label='Actual', color='blue')
plt.plot(anomaly_df['Date'], anomaly_df['Expected'], label='Expected', color='green', alpha=0.7)

# Mark anomalies
anomaly_points = anomaly_df[anomaly_df['anomaly_score'] == -1]
plt.scatter(
    anomaly_points['Date'], 
    anomaly_points['Actual'],
    color='red',
    label='Anomalies',
    s=50,
    zorder=5
)

plt.title('NYC 311 Call Volume: Actual vs Expected with Anomalies')
plt.xlabel('Date')
plt.ylabel('Number of Calls')
plt.legend()
plt.grid(True)
plt.savefig('data/anomalies.png')
plt.close()

print("\nAnomaly detection complete!")
