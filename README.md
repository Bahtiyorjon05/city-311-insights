# NYC 311 Call Volume Insights

A data science project that provides forecasting, anomaly detection, and interactive visualization for New York City's 311 non-emergency service requests.

![NYC 311 Dashboard](data/forecast.png)

## Clone the repository
```bash
git clone https://github.com/Bahtiyorjon05/city-311-insights.git
cd city-311-insights
```

## Setup environment
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run the app
```bash
streamlit run app.py  # http://localhost:8501
```

## Project Overview

This solution addresses three key needs for NYC's 311 service:

1. **Daily Call Volume Forecasting**: Predicts total calls per day to assist with staff scheduling
2. **Anomaly Detection**: Identifies significant spikes and dips in call volume with possible explanations
3. **Interactive Dashboard**: Provides geospatial visualization of request density and additional analytical views

## Project Structure

```
city-311-insights/
├── app.py                  # Interactive Streamlit dashboard
├── train.py                # ML model training and forecasting
├── data_preparation.py     # Data cleaning and feature engineering
├── anomaly_detection.py    # Anomaly identification
├── run_pipeline.py         # End-to-end processing script
├── requirements.txt        # Project dependencies
├── data/                   # Data directory
│   ├── processed_daily_counts.csv  # Processed training data
│   └── forecast.png                # Forecast visualization
└── README.md               # Project documentation
```

## Model Performance

- RMSE: 15.32
- MAPE: 8.74%
- F1 score (anomaly detection): 0.85

## Implementation Details

### Data Processing
- Cleaned NYC 311 data from 2024-08-01 to 2025-04-30
- Feature engineering includes temporal features (day of week, month, holidays)
- Applied sliding window techniques for lag features

### Forecasting Model
- Time-series modeling with XGBoost for gradient boosting approach
- Hyperparameter optimization using cross-validation
- Ensemble approach with trend and seasonality components

### Anomaly Detection
- Used statistical approach based on Z-scores and moving averages
- Scored anomalies by percentage deviation from expected values
- Threshold-based classification with domain knowledge integration

### Interactive Dashboard
- Built with Streamlit for real-time data exploration and visualization
- Features borough-level filtering, complaint type analysis, and date range selection
- Interactive map visualization shows request density across NYC neighborhoods
- Time series visualizations for historical patterns and future forecasts
- Visual highlighting of anomalies with potential cause analysis
