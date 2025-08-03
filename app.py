import streamlit as st
import pandas as pd
import numpy as np
import pydeck as pdk
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pickle
import os

# Page configuration
st.set_page_config(
    page_title="NYC 311 Insights Dashboard",
    page_icon="📞",
    layout="wide"
)

# Custom CSS with improved styling
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
        padding: 0.5rem;
    }
    .stApp header {
        background-color: #1a68c7;
    }
    .title-text {
        font-size: 2.8rem;
        font-weight: 700;
        color: #1a68c7;
        margin-bottom: 0.2rem;
        padding: 0.5rem 0;
    }
    .subtitle-text {
        font-size: 1.3rem;
        font-weight: 400;
        color: #555;
        margin-bottom: 1.5rem;
    }
    .card {
        border-radius: 8px;
        background-color: #fff;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.12);
        padding: 1.2rem;
        margin-bottom: 1.5rem;
        border-left: 4px solid #1a68c7;
    }
    .card h2 {
        color: #1a68c7;
        font-size: 1.6rem;
        margin-bottom: 1rem;
        font-weight: 600;
    }
    .metric-card {
        background-color: #ffffff;
        border-radius: 8px;
        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        padding: 1rem;
        border-left: 4px solid #1a68c7;
        margin-bottom: 0.8rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 16px;
        background-color: #f0f2f6;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1a68c7 !important;
        color: white !important;
    }
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .viewerBadge_container__1QSob {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Title
st.markdown("<h1 class='title-text'>NYC 311 Insights Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle-text'>Visualizing and forecasting non-emergency service requests across New York City</p>", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load all required datasets"""
    # Load training data - limited sample for the dashboard
    try:
        train_data = pd.read_csv('data/train.csv')
        # Convert column names to lowercase
        train_data.rename(columns={
            'Created Date': 'created_date',
            'Borough': 'borough',
            'Complaint Type': 'complaint_type',
            'Status': 'status'
        }, inplace=True)
        train_data['created_date'] = pd.to_datetime(train_data['created_date'])
        
        # Keep only recent data for map visualization (past 30 days of training data)
        train_data_end = train_data['created_date'].max()
        recent_data = train_data[train_data['created_date'] >= (train_data_end - timedelta(days=30))]
        
    except FileNotFoundError:
        # If no data is available, create dummy data for dashboard demonstration
        st.warning("Training data not found. Using synthetic data for demonstration.")
        
        # Generate synthetic data for demo
        n_samples = 10000
        boroughs = ['MANHATTAN', 'BROOKLYN', 'QUEENS', 'BRONX', 'STATEN ISLAND']
        complaint_types = ['Noise', 'Illegal Parking', 'Water Leak', 'Heat/Hot Water', 'Street Condition']
        
        dates = pd.date_range(start='2025-04-01', end='2025-04-30')
        recent_data = pd.DataFrame({
            'created_date': np.random.choice(dates, n_samples),
            'borough': np.random.choice(boroughs, n_samples),
            'complaint_type': np.random.choice(complaint_types, n_samples),
            'latitude': np.random.uniform(40.5, 40.9, n_samples),
            'longitude': np.random.uniform(-74.05, -73.7, n_samples),
            'status': np.random.choice(['Closed', 'Open', 'In Progress'], n_samples)
        })
    
    # Load daily counts data
    try:
        daily_counts = pd.read_csv('data/processed_daily_counts.csv')
        daily_counts['date'] = pd.to_datetime(daily_counts['date'])
    except FileNotFoundError:
        # Create synthetic daily counts
        st.warning("Daily counts data not found. Using synthetic data for demonstration.")
        start_date = datetime(2024, 8, 1)
        end_date = datetime(2025, 4, 30)
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        
        # Generate realistic call volume pattern
        base_volume = 20000
        trend = np.linspace(0, 5000, len(dates))  # Increasing trend
        weekly = 3000 * (np.cos(np.arange(len(dates)) * (2 * np.pi / 7)) + 1)  # Weekly pattern
        noise = np.random.normal(0, 1000, len(dates))  # Random noise
        
        call_counts = base_volume + trend + weekly + noise
        call_counts = np.maximum(call_counts, 5000)  # Ensure no negative values
        
        daily_counts = pd.DataFrame({
            'date': dates,
            'call_count': call_counts.astype(int)
        })
        
        # Add temporal features
        daily_counts['year'] = daily_counts['date'].dt.year
        daily_counts['month'] = daily_counts['date'].dt.month
        daily_counts['day'] = daily_counts['date'].dt.day
        daily_counts['dayofweek'] = daily_counts['date'].dt.dayofweek
        daily_counts['is_weekend'] = daily_counts['dayofweek'].isin([5, 6]).astype(int)
    
    # Load forecast data
    try:
        forecast = pd.read_csv('submission.csv')
        forecast['Date'] = pd.to_datetime(forecast['Date'])
    except FileNotFoundError:
        st.warning("Forecast data not found. Using synthetic forecast for demonstration.")
        forecast_start = datetime(2025, 5, 1)
        forecast_end = datetime(2025, 8, 1)
        forecast_dates = pd.date_range(start=forecast_start, end=forecast_end, freq='D')
        
        # Generate realistic forecast continuation
        last_value = daily_counts['call_count'].iloc[-1] if 'daily_counts' in locals() else 25000
        forecast_trend = np.linspace(0, 2000, len(forecast_dates))
        forecast_weekly = 3000 * (np.cos(np.arange(len(forecast_dates)) * (2 * np.pi / 7)) + 1)
        forecast_values = last_value + forecast_trend + forecast_weekly
        
        forecast = pd.DataFrame({
            'Date': forecast_dates,
            'Predicted_Total_Calls': forecast_values.astype(int)
        })
    
    # Load anomalies data
    try:
        anomalies = pd.read_csv('anomalies.csv')
        anomalies['Date'] = pd.to_datetime(anomalies['Date'])
        # Map columns to expected names if they exist
        if 'Percent_Difference' in anomalies.columns and 'Anomaly_Score' not in anomalies.columns:
            anomalies['Anomaly_Score'] = anomalies['Percent_Difference']
        if 'Call_Volume' in anomalies.columns and 'Actual' not in anomalies.columns:
            anomalies['Actual'] = anomalies['Call_Volume']
        if 'Expected_Volume' in anomalies.columns and 'Expected' not in anomalies.columns:
            anomalies['Expected'] = anomalies['Expected_Volume']
    except FileNotFoundError:
        st.warning("Anomalies data not found. Using synthetic anomalies for demonstration.")
        
        # Generate synthetic anomalies
        anomaly_dates = [
            '2025-01-01', '2025-02-17', '2025-03-15', 
            '2025-03-30', '2025-04-15', '2025-01-15', 
            '2025-02-01', '2025-02-28', '2025-03-20', 
            '2025-04-01'
        ]
        
        anomalies = pd.DataFrame({
            'Date': pd.to_datetime(anomaly_dates),
            'Actual': np.random.randint(15000, 35000, len(anomaly_dates)),
            'Expected': np.random.randint(15000, 35000, len(anomaly_dates)),
            'Anomaly_Score': np.concatenate([
                np.random.uniform(20, 50, 5),  # Positive anomalies
                np.random.uniform(-50, -20, 5)  # Negative anomalies
            ]),
            'Note': ['New Year Holiday', 'Presidents Day', 'Weekend Storm', 
                     'System Issue', 'Tax Deadline', 'Cold Weather', 
                     'System Outage', 'Month End', 'Spring Break', 'April Fools']
        })
    
    return recent_data, daily_counts, forecast, anomalies

# Load data
with st.spinner("Loading data..."):
    recent_data, daily_counts, forecast, anomalies = load_data()

# Add a row of key metrics
st.markdown("""
<div style="margin: 10px 0 30px 0;">
    <div class="card" style="padding: 0;">
        <div style="padding: 15px 10px 5px 15px;">
            <h3 style="color: #1a68c7; font-size: 1.2rem; margin: 0 0 10px 0;">📊 Key Metrics</h3>
        </div>
        <div style="display: flex; flex-wrap: wrap; justify-content: space-around; padding: 0 10px 15px 10px;">
""", unsafe_allow_html=True)

metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

# Try to calculate metrics safely
try:
    total_calls = len(recent_data)
    total_closed = len(recent_data[recent_data['status'] == 'Closed']) if 'status' in recent_data.columns else 0
    avg_daily = int(daily_counts['call_count'].mean()) if 'call_count' in daily_counts.columns else 0
    unique_types = recent_data['complaint_type'].nunique() if 'complaint_type' in recent_data.columns else 0
    
    with metric_col1:
        st.metric(label="Total Requests", value=f"{total_calls:,}", delta="30 days")
    with metric_col2:
        st.metric(label="Closed Requests", value=f"{total_closed:,}", delta=f"{total_closed/total_calls*100:.1f}%" if total_calls > 0 else "0%")
    with metric_col3:
        st.metric(label="Avg Daily Volume", value=f"{avg_daily:,}")
    with metric_col4:
        st.metric(label="Request Types", value=f"{unique_types}")
except Exception as e:
    st.warning(f"Could not calculate summary metrics: {e}")

st.markdown("""
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Sidebar for filters with improved styling
st.sidebar.markdown("""
<div style="text-align: center; padding: 10px 0; background-color: #1a68c7; color: white; border-radius: 5px; margin-bottom: 20px;">
    <h2 style="font-size: 1.5rem; margin: 0;">📊 Dashboard Controls</h2>
</div>
""", unsafe_allow_html=True)

# Date range filter with improved styling
st.sidebar.markdown("""
<div style="background-color: #f0f2f6; padding: 10px; border-radius: 5px; margin-bottom: 20px;">
    <h3 style="font-size: 1.1rem; color: #1a68c7; margin-bottom: 10px;">📅 Time Period</h3>
</div>
""", unsafe_allow_html=True)

min_date = daily_counts['date'].min().date()
max_date = daily_counts['date'].max().date()
forecast_end = forecast['Date'].max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(max_date - timedelta(days=90), max_date),
    min_value=min_date,
    max_value=max_date
)

if len(date_range) == 2:
    start_date, end_date = date_range
    filtered_daily = daily_counts[(daily_counts['date'].dt.date >= start_date) & 
                                 (daily_counts['date'].dt.date <= end_date)]
else:
    filtered_daily = daily_counts.copy()

# Location filters with improved styling
st.sidebar.markdown("""
<div style="background-color: #f0f2f6; padding: 10px; border-radius: 5px; margin-bottom: 20px; margin-top: 20px;">
    <h3 style="font-size: 1.1rem; color: #1a68c7; margin-bottom: 10px;">🗽 Location Filters</h3>
</div>
""", unsafe_allow_html=True)

# Borough filter for the map with improved styling
try:
    available_boroughs = sorted(recent_data['borough'].unique()) if 'borough' in recent_data.columns else []
    if available_boroughs:
        selected_boroughs = st.sidebar.multiselect(
            "Select Boroughs",
            available_boroughs,
            default=available_boroughs,
            help="Filter 311 requests by borough"
        )
        
        if selected_boroughs:
            map_data = recent_data[recent_data['borough'].isin(selected_boroughs)]
        else:
            map_data = recent_data.copy()
    else:
        st.sidebar.warning("Borough data is not available")
        map_data = recent_data.copy()
except Exception as e:
    st.sidebar.error(f"Error loading borough data: {e}")
    map_data = recent_data.copy()

# Content filters with improved styling
st.sidebar.markdown("""
<div style="background-color: #f0f2f6; padding: 10px; border-radius: 5px; margin-bottom: 20px; margin-top: 20px;">
    <h3 style="font-size: 1.1rem; color: #1a68c7; margin-bottom: 10px;">📋 Request Details</h3>
</div>
""", unsafe_allow_html=True)

# Complaint type filter with improved styling
try:
    available_complaints = sorted(recent_data['complaint_type'].unique()) if 'complaint_type' in recent_data.columns else []
    if available_complaints:
        selected_complaints = st.sidebar.multiselect(
            "Complaint Types",
            available_complaints,
            default=[],
            help="Filter by specific complaint types (none selected = show all)"
        )
        
        if selected_complaints:
            map_data = map_data[map_data['complaint_type'].isin(selected_complaints)]
    else:
        st.sidebar.warning("Complaint type data is not available")
except Exception as e:
    st.sidebar.error(f"Error loading complaint type data: {e}")

# Status filter with improved styling
try:
    available_statuses = sorted(recent_data['status'].unique()) if 'status' in recent_data.columns else []
    if available_statuses:
        selected_statuses = st.sidebar.multiselect(
            "Request Status",
            available_statuses,
            default=available_statuses,
            help="Filter by request status"
        )
        
        if selected_statuses:
            map_data = map_data[map_data['status'].isin(selected_statuses)]
    else:
        st.sidebar.warning("Status data is not available")
except Exception as e:
    st.sidebar.error(f"Error loading status data: {e}")

if selected_statuses:
    map_data = map_data[map_data['status'].isin(selected_statuses)]

# Dashboard main content - improved layout with better width ratio
st.markdown("### 📊 Data Visualization")
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("<div class='card'><h2>📈 Daily Call Volume Forecast</h2></div>", unsafe_allow_html=True)
    
    # Create forecasting chart with improved styling
    fig = go.Figure(layout=dict(
        height=450,
        margin=dict(l=40, r=40, t=40, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        hovermode="x unified",
        plot_bgcolor='rgba(250,250,250,0.9)'
    ))
    
    # Historical data
    fig.add_trace(go.Scatter(
        x=daily_counts['date'],
        y=daily_counts['call_count'],
        mode='lines',
        name='Historical',
        line=dict(color='#1a68c7', width=2)
    ))
    
    # Forecast data
    fig.add_trace(go.Scatter(
        x=forecast['Date'],
        y=forecast['Predicted_Total_Calls'],
        mode='lines',
        name='Forecast',
        line=dict(color='#ff7043', width=2, dash='dash')
    ))
    
    # Set up shapes and annotations
    shapes = []
    annotations = []
    
    # Highlight filtered range
    if len(date_range) == 2:
        start_date, end_date = date_range
        # Add rectangle shape for filtered range
        shapes.append({
            'type': 'rect',
            'x0': start_date,
            'x1': end_date,
            'y0': 0,
            'y1': 1,
            'yref': 'paper',
            'fillcolor': 'LightSkyBlue',
            'opacity': 0.2,
            'layer': 'below',
            'line_width': 0
        })
    
    # Add vertical line for current date
    shapes.append({
        'type': 'line',
        'x0': max_date,
        'x1': max_date,
        'y0': 0,
        'y1': 1,
        'yref': 'paper',
        'line': {
            'color': 'green',
            'width': 2,
            'dash': 'dash',
        }
    })
    
    # Add annotation for the vertical line
    annotations.append({
        'x': max_date,
        'y': 1,
        'yref': 'paper',
        'showarrow': False,
        'text': 'Last Training Date',
        'bgcolor': 'rgba(255, 255, 255, 0.8)',
        'font': {'color': 'green'}
    })
    
    # Apply shapes and annotations
    fig.update_layout(shapes=shapes, annotations=annotations)
    
    # Mark anomalies - with better error handling
    try:
        for i, row in anomalies.iterrows():
            # Use safe access for Anomaly_Score with fallback to Percent_Difference
            if 'Anomaly_Score' in row:
                score = row['Anomaly_Score']
            elif 'Percent_Difference' in row:
                score = row['Percent_Difference']
            else:
                score = 0
                
            # Determine color based on score
            marker_color = 'red' if score > 0 else 'purple'
            
            # Use safe dictionary access to prevent errors
            date_val = row.get('Date', None)
            actual_val = row.get('Actual', 0)
            note_val = row.get('Note', 'Unknown')
            
            if date_val is not None:
                fig.add_trace(go.Scatter(
                    x=[date_val],
                    y=[actual_val],
                    mode='markers',
                    marker=dict(size=10, color=marker_color, symbol='circle'),
                    name=f"Anomaly: {note_val}",
                    showlegend=i < 3  # Show only first 3 in legend to avoid clutter
                ))
    except Exception as e:
        st.warning(f"Could not plot anomalies: {e}")
    
    # Layout
    fig.update_layout(
        title="NYC 311 Call Volume: Historical Data and Future Forecast",
        xaxis_title="Date",
        yaxis_title="Number of Calls",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        height=400,
        margin=dict(l=20, r=20, t=60, b=20)
    )
    
    st.plotly_chart(fig, use_container_width=True)

    # Map visualization with improved styling
    st.markdown("<div class='card'><h2>🗺️ 311 Request Distribution Map</h2></div>", unsafe_allow_html=True)
    
    if len(map_data) > 0 and 'latitude' in map_data.columns and 'longitude' in map_data.columns:
        try:
            # Filter out invalid coordinates
            valid_data = map_data.dropna(subset=['latitude', 'longitude'])
            valid_data = valid_data[(valid_data['latitude'] > 39) & (valid_data['latitude'] < 41) & 
                                   (valid_data['longitude'] > -75) & (valid_data['longitude'] < -73)]
            
            if len(valid_data) > 0:
                # Create custom color scale - blue to red gradient
                color_range = [
                    [65, 182, 196],
                    [127, 205, 187],
                    [199, 233, 180],
                    [237, 248, 177],
                    [255, 255, 204],
                    [255, 237, 160],
                    [254, 217, 118],
                    [254, 178, 76],
                    [253, 141, 60],
                    [252, 78, 42],
                    [227, 26, 28],
                ]
                
                # Create a hex bin layer with improved styling
                layer = pdk.Layer(
                    "HexagonLayer",
                    data=valid_data,
                    get_position=['longitude', 'latitude'],
                    radius=150,
                    elevation_scale=5,
                    elevation_range=[0, 1000],
                    pickable=True,
                    extruded=True,
                    coverage=0.85,
                    auto_highlight=True,
                    color_range=color_range,
                )
                
                # Set the viewport location
                view_state = pdk.ViewState(
                    longitude=-73.97,
                    latitude=40.72,
                    zoom=10.5,
                    min_zoom=9,
                    max_zoom=15,
                    pitch=45,
                    bearing=-20
                )
                
                # Render the map with enhanced styling
                st.pydeck_chart(pdk.Deck(
                    map_style='mapbox://styles/mapbox/light-v10',
                    initial_view_state=view_state,
                    layers=[layer],
                    tooltip={
                        "html": "<div style='background-color: rgba(42, 42, 42, 0.95); color: white; padding: 10px; border-radius: 5px;'>"
                                "<b>Call Count:</b> {elevationValue}<br>"
                                "<b>Area:</b> NYC</div>",
                        "style": {"color": "white"}
                    }
                ))
                
                # Add a small caption below the map
                st.caption("Hexagonal binning showing the density of 311 calls across NYC. Taller hexagons indicate more calls.")
            else:
                st.warning("No valid coordinate data available for the selected filters")
        except Exception as e:
            st.error(f"Error rendering map: {e}")
    else:
        st.warning("No location data available for the selected filters")

with col2:
    # Top anomalies with improved styling
    st.markdown("<div class='card'><h2>🔍 Top Anomalies</h2></div>", unsafe_allow_html=True)
    
    # Separate positive and negative anomalies
    # First, determine which column to use for anomaly scores
    score_column = 'Anomaly_Score' if 'Anomaly_Score' in anomalies.columns else 'Percent_Difference' 
    
    # Then use the determined column for filtering
    positive_anomalies = anomalies[anomalies[score_column] > 0].copy().sort_values(by=score_column, ascending=False)
    negative_anomalies = anomalies[anomalies[score_column] < 0].copy().sort_values(by=score_column)
    
    # Format anomalies for display
    positive_anomalies['Type'] = 'Spike'
    negative_anomalies['Type'] = 'Dip'
    
    # Display tabs for spikes and dips with improved styling
    tab1, tab2 = st.tabs(["📈 Significant Spikes", "📉 Significant Dips"])
    
    with tab1:
        if len(positive_anomalies) > 0:
            for _, row in positive_anomalies.head(5).iterrows():  # Limit to top 5 for better display
                st.markdown(f"""
                <div class="metric-card">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <div style="flex: 0 0 40%;">
                            <div style="font-size: 0.9rem; color: #555;">Date</div>
                            <div style="font-size: 1.2rem; font-weight: 600;">{row['Date'].strftime('%Y-%m-%d')}</div>
                        </div>
                        <div style="flex: 0 0 60%; text-align: right;">
                            <div style="font-size: 0.9rem; color: #555;">Actual vs Expected</div>
                            <div style="font-size: 1.2rem; font-weight: 600; color: #ff4b4b;">
                                {int(row.get('Actual', row.get('Call_Volume', 0))):,} / {int(row.get('Expected', row.get('Expected_Volume', 0))):,}
                                <span style="color: #ff4b4b; font-size: 1rem; margin-left: 5px;">
                                    (+{abs(row.get('Anomaly_Score', row.get('Percent_Difference', 0))):.1f}%)
                                </span>
                            </div>
                        </div>
                    </div>
                    <div style="margin-top: 5px; padding-top: 5px; border-top: 1px solid #eee;">
                        <div style="font-size: 0.9rem; color: #555;">Probable Cause</div>
                        <div style="font-size: 1rem;">{row.get('Note', row.get('Possible_Cause', 'Unknown'))}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No significant spikes detected")
    
    with tab2:
        if len(negative_anomalies) > 0:
            for _, row in negative_anomalies.head(5).iterrows():  # Limit to top 5 for better display
                st.markdown(f"""
                <div class="metric-card">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <div style="flex: 0 0 40%;">
                            <div style="font-size: 0.9rem; color: #555;">Date</div>
                            <div style="font-size: 1.2rem; font-weight: 600;">{row['Date'].strftime('%Y-%m-%d')}</div>
                        </div>
                        <div style="flex: 0 0 60%; text-align: right;">
                            <div style="font-size: 0.9rem; color: #555;">Actual vs Expected</div>
                            <div style="font-size: 1.2rem; font-weight: 600; color: #5470d6;">
                                {int(row.get('Actual', row.get('Call_Volume', 0))):,} / {int(row.get('Expected', row.get('Expected_Volume', 0))):,}
                                <span style="color: #5470d6; font-size: 1rem; margin-left: 5px;">
                                    ({row.get('Anomaly_Score', row.get('Percent_Difference', 0)):.1f}%)
                                </span>
                            </div>
                        </div>
                    </div>
                    <div style="margin-top: 5px; padding-top: 5px; border-top: 1px solid #eee;">
                        <div style="font-size: 0.9rem; color: #555;">Probable Cause</div>
                        <div style="font-size: 1rem;">{row.get('Note', row.get('Possible_Cause', 'Unknown'))}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No significant dips detected")
    
    # Complaint type distribution with improved styling
    st.markdown("<div class='card'><h2>📋 Top Complaint Types</h2></div>", unsafe_allow_html=True)
    
    # Aggregate complaint types
    try:
        if 'complaint_type' in recent_data.columns:
            top_complaints = recent_data['complaint_type'].value_counts().reset_index()
            top_complaints.columns = ['complaint_type', 'count']
            top_complaints = top_complaints.head(10)
            has_complaint_data = True
        else:
            st.warning("Complaint type data is not available")
            has_complaint_data = False
    except Exception as e:
        st.warning(f"Could not process complaint data: {e}")
        has_complaint_data = False
    
    # Create horizontal bar chart with improved styling
    if has_complaint_data:
        fig = px.bar(
            top_complaints,
            y='complaint_type',
            x='count',
            orientation='h',
            color='count',
            color_continuous_scale='Blues',
            labels={'complaint_type': 'Complaint Type', 'count': 'Number of Calls'},
            height=400,
        )
        
        fig.update_layout(
            margin=dict(l=0, r=10, t=10, b=0),
            yaxis=dict(
                tickfont=dict(size=12),
                title_font=dict(size=14)
            ),
            xaxis=dict(
                title_font=dict(size=14)
            ),
            coloraxis_colorbar=dict(
                title=dict(
                    text="Call Count",
                    font=dict(size=12)
                ),
                tickfont=dict(size=10),
            ),
            plot_bgcolor='rgba(250,250,250,0.9)'
        )
    
    fig.update_layout(
        yaxis={'categoryorder':'total ascending'},
        height=400,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Borough distribution with improved styling
    st.markdown("<div class='card'><h2>🗽 Call Volume by Borough</h2></div>", unsafe_allow_html=True)
    
    # Aggregate by borough
    try:
        if 'borough' in recent_data.columns:
            borough_counts = recent_data['borough'].value_counts().reset_index()
            borough_counts.columns = ['borough', 'count']
            has_borough_data = True
            
            # Calculate percentages for annotations
            total = borough_counts['count'].sum()
            borough_counts['percentage'] = borough_counts['count'] / total * 100
        else:
            st.warning("Borough data is not available")
            has_borough_data = False
    except Exception as e:
        st.warning(f"Could not process borough data: {e}")
        has_borough_data = False
    
    # Create pie chart with improved styling
    if has_borough_data:
        colors = px.colors.qualitative.Bold
        fig = px.pie(
            borough_counts,
            names='borough',
            values='count',
            hole=0.4,
            color_discrete_sequence=colors,
        )
        
        # Add percentages as annotations
        for i, row in borough_counts.iterrows():
            fig.add_annotation(
                text=f"{row['percentage']:.1f}%",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=20, color="black"),
            )
        
        fig.update_layout(
            height=400,
            margin=dict(l=10, r=10, t=20, b=30),
            legend=dict(
                orientation="h", 
                yanchor="bottom", 
                y=-0.2, 
                xanchor="center", 
                x=0.5,
                font=dict(size=12)
            ),
            annotations=[
                dict(
                    text="Total<br>Calls",
                    x=0.5, y=0.5,
                    font=dict(size=16, color="#555"),
                    showarrow=False
                )
            ]
        )
    
    st.plotly_chart(fig, use_container_width=True)

# Add weekly and monthly patterns with improved styling
st.markdown("<div class='card'><h2>📊 Call Volume Patterns</h2><p style='color: #555; margin-top: 5px;'>Analysis of call volume by day of week and month</p></div>", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    # Weekly pattern
    daily_counts['dayofweek_name'] = daily_counts['date'].dt.day_name()
    weekly_pattern = daily_counts.groupby('dayofweek_name')['call_count'].mean().reindex([
        'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'
    ])
    
    # Create more visually appealing weekly pattern chart
    fig = px.bar(
        x=weekly_pattern.index,
        y=weekly_pattern.values,
        labels={'x': 'Day of Week', 'y': 'Average Call Volume'},
        color=weekly_pattern.values,
        color_continuous_scale='Blues',
        title='<b>Daily Pattern</b>: Call Volume by Day of Week'
    )
    
    # Add day of week pattern insights
    max_day = weekly_pattern.idxmax()
    min_day = weekly_pattern.idxmin()
    weekday_avg = weekly_pattern.loc[['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']].mean()
    weekend_avg = weekly_pattern.loc[['Saturday', 'Sunday']].mean()
    weekday_weekend_diff = ((weekday_avg - weekend_avg) / weekend_avg * 100)
    
    fig.update_layout(
        height=350,
        margin=dict(l=20, r=20, t=60, b=20),
        plot_bgcolor='rgba(250,250,250,0.9)',
        title_font=dict(size=16, color='#1a68c7'),
        xaxis=dict(tickfont=dict(size=12)),
        yaxis=dict(tickfont=dict(size=12)),
        showlegend=False
    )
    
    # Add annotation for highest day
    fig.add_annotation(
        x=max_day,
        y=weekly_pattern.max() * 1.05,
        text="Peak Day",
        showarrow=True,
        arrowhead=2,
        arrowsize=1,
        arrowwidth=2,
        arrowcolor="#1a68c7",
        font=dict(color="#1a68c7")
    )
    
    st.plotly_chart(fig, use_container_width=True)

with col2:
    # Monthly pattern
    daily_counts['month_name'] = daily_counts['date'].dt.month_name()
    monthly_pattern = daily_counts.groupby('month_name')['call_count'].mean()
    
    # Reorder months
    month_order = ['January', 'February', 'March', 'April', 'May', 'June', 
                   'July', 'August', 'September', 'October', 'November', 'December']
    monthly_pattern = monthly_pattern.reindex(
        [m for m in month_order if m in monthly_pattern.index]
    )
    
    # Create more visually appealing monthly pattern chart
    fig = px.line(
        x=monthly_pattern.index,
        y=monthly_pattern.values,
        markers=True,
        labels={'x': 'Month', 'y': 'Average Call Volume'},
        title='<b>Seasonal Pattern</b>: Call Volume by Month',
        line_shape='spline', # Smoother line
        color_discrete_sequence=['#1a68c7'],
    )
    
    # Add markers for points
    fig.add_trace(
        go.Scatter(
            x=monthly_pattern.index,
            y=monthly_pattern.values,
            mode='markers',
            marker=dict(size=10, color='#1a68c7'),
            showlegend=False
        )
    )
    
    # Add trend area
    fig.add_trace(
        go.Scatter(
            x=monthly_pattern.index,
            y=monthly_pattern.values,
            fill='tozeroy',
            fillcolor='rgba(26, 104, 199, 0.1)',
            line=dict(width=0),
            showlegend=False
        )
    )
    
    # Identify seasonal peaks
    peak_month = monthly_pattern.idxmax()
    low_month = monthly_pattern.idxmin()
    
    fig.update_layout(
        height=350,
        margin=dict(l=20, r=20, t=60, b=20),
        plot_bgcolor='rgba(250,250,250,0.9)',
        title_font=dict(size=16, color='#1a68c7'),
        xaxis=dict(tickfont=dict(size=12)),
        yaxis=dict(tickfont=dict(size=12)),
        showlegend=False
    )
    
    # Add annotation for peak month
    fig.add_annotation(
        x=peak_month,
        y=monthly_pattern.max() * 1.05,
        text="Peak Month",
        showarrow=True,
        arrowhead=2,
        arrowsize=1,
        arrowwidth=2,
        arrowcolor="#1a68c7",
        font=dict(color="#1a68c7")
    )
    
    st.plotly_chart(fig, use_container_width=True)

# Footer with improved design
st.markdown("""
<div style="background-color: #1a68c7; padding: 20px; border-radius: 5px; margin-top: 30px; color: white; text-align: center;">
    <h3 style="font-size: 1.3rem; margin-bottom: 10px;">NYC 311 Insights Dashboard</h3>
    <p>This dashboard analyzes non-emergency service requests (311 calls) across New York City to identify trends, anomalies, and forecasts to help improve city services.</p>
    <div style="display: flex; justify-content: center; margin-top: 15px;">
        <div style="margin: 0 15px;">
            <h4 style="font-size: 1rem; margin-bottom: 5px;">Data Sources</h4>
            <p style="font-size: 0.9rem;">NYC Open Data, 311 Service Requests</p>
        </div>
        <div style="margin: 0 15px;">
            <h4 style="font-size: 1rem; margin-bottom: 5px;">Technologies</h4>
            <p style="font-size: 0.9rem;">Python, Streamlit, Pandas, Plotly</p>
        </div>
        <div style="margin: 0 15px;">
            <h4 style="font-size: 1rem; margin-bottom: 5px;">Last Updated</h4>
            <p style="font-size: 0.9rem;">August 2025</p>
        </div>
    </div>
    <p style="margin-top: 15px; font-size: 0.8rem;">© 2025 City 311 Insights | Developed for NYC Data Challenge</p>
</div>
""", unsafe_allow_html=True)
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: gray;'>NYC 311 Insights Dashboard | Data from NYC Open Data | HumbleBeeAI Hackathon 2025</p>", 
    unsafe_allow_html=True
)
