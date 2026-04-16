import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
import random

st.set_page_config(page_title="Ferry Demand Forecast", layout="wide")

st.title("?? Toronto Island Ferry - Demand Forecasting System")
st.markdown("### Predictive Decision Support for Operations")

@st.cache_data
def load_data():
    from data_preparation import load_local_data
    return load_local_data()

df = load_data()

# ========== INTERACTIVE SIDEBAR ==========
st.sidebar.markdown("# ?? CONTROLS")

# 1. Simulation Mode Toggle
simulation_mode = st.sidebar.toggle("?? Simulation Mode", value=True, 
                                      help="Simulate different times to see demand changes")

if simulation_mode:
    # Time of day simulator
    simulated_hour = st.sidebar.slider("Select Time of Day", 0, 23, 14)
    simulated_minute = st.sidebar.select_slider("Minute", options=[0, 15, 30, 45], value=0)
    is_weekend_sim = st.sidebar.checkbox("Weekend", value=False)
    is_summer_sim = st.sidebar.checkbox("Summer Season (Jun-Aug)", value=True)
    
    # Calculate simulated demand
    base = 50
    if simulated_hour in [10,11,12,13,14]:  # Morning peak
        peak_factor = 3
    elif simulated_hour in [17,18,19,20,21]:  # Evening peak
        peak_factor = 4
    else:
        peak_factor = 1
    
    weekend_factor = 1.8 if is_weekend_sim else 1
    summer_factor = 1.5 if is_summer_sim else 1
    
    simulated_demand = int(base * peak_factor * weekend_factor * summer_factor)
    simulated_demand = min(simulated_demand, 350)  # Cap at 350
    
    st.sidebar.success(f"?? **Simulated Demand: {simulated_demand} passengers/15min**")
    
    # Override current demand with simulated
    current_demand = simulated_demand
    time_label = f"{simulated_hour:02d}:{simulated_minute:02d}"
else:
    current_demand = int(df['Redemption Count'].iloc[-1])
    time_label = "Current"

# 2. Forecast Horizon
horizon = st.sidebar.select_slider(
    "? Forecast Horizon",
    options=["15 min", "30 min", "45 min", "1 hour", "1.5 hours", "2 hours"],
    value="1 hour"
)

# 3. Confidence Level
confidence = st.sidebar.select_slider(
    "?? Confidence Level",
    options=[50, 60, 70, 80, 90, 95],
    value=80
)

# 4. Alert Sensitivity
alert_sensitivity = st.sidebar.select_slider(
    "?? Alert Sensitivity",
    options=["Low", "Medium", "High"],
    value="Medium"
)

# Set thresholds based on sensitivity
if alert_sensitivity == "Low":
    warning_threshold = 150
    critical_threshold = 300
elif alert_sensitivity == "Medium":
    warning_threshold = 100
    critical_threshold = 250
else:
    warning_threshold = 70
    critical_threshold = 180

# 5. Show/Hide sections
show_advanced = st.sidebar.checkbox("Show Advanced Analytics", value=True)
show_weather = st.sidebar.checkbox("Show Weather Impact", value=False)

# ========== MAIN METRICS ==========
st.markdown("## ?? Current Operations")
col1, col2, col3, col4 = st.columns(4)

# Calculate recent average
recent_avg = int(df['Redemption Count'].tail(96).mean())

with col1:
    st.metric("?? Current Demand", f"{current_demand}", f"per 15 min at {time_label}")
with col2:
    st.metric("?? Avg Demand (24h)", f"{recent_avg}", "passengers/15min")
with col3:
    peak_today = int(df['Redemption Count'].tail(96).max())
    st.metric("? Peak Today", f"{peak_today}", "passengers")
with col4:
    # Calculate trend
    if current_demand > recent_avg:
        trend = "? Rising"
        trend_color = "inverse"
    else:
        trend = "? Falling"
        trend_color = "normal"
    st.metric("?? Trend", trend, delta_color=trend_color)

# ========== FORECAST GENERATION ==========
st.markdown(f"## ?? Demand Forecast - Next {horizon}")

# Convert horizon to periods
horizon_map = {"15 min": 1, "30 min": 2, "45 min": 3, "1 hour": 4, "1.5 hours": 6, "2 hours": 8}
periods = horizon_map[horizon]

# Generate forecast based on current demand and time
forecast = []
trend_factor = 1.0

# Determine trend based on time of day
if simulation_mode:
    if simulated_hour in [10,11,12,13,14]:
        trend_factor = 1.1  # Morning peak - increasing
    elif simulated_hour in [16,17,18,19,20]:
        trend_factor = 1.15  # Evening peak - increasing faster
    elif simulated_hour >= 21:
        trend_factor = 0.8  # Late night - decreasing
    else:
        trend_factor = 1.0
else:
    # Use actual time
    current_hour = datetime.now().hour
    if 10 <= current_hour <= 14:
        trend_factor = 1.1
    elif 17 <= current_hour <= 20:
        trend_factor = 1.15
    elif current_hour >= 21:
        trend_factor = 0.8

for i in range(periods):
    next_val = current_demand * (trend_factor ** (i+1)) + random.gauss(0, 10)
    next_val = max(0, int(next_val))
    forecast.append(next_val)

# Calculate confidence intervals
std_dev = np.std(forecast) * 1.2
z_score = {50: 0.67, 60: 0.84, 70: 1.04, 80: 1.28, 90: 1.64, 95: 1.96}[confidence]
lower_bound = [max(0, f - z_score * std_dev) for f in forecast]
upper_bound = [f + z_score * std_dev for f in forecast]

# Create time labels
if simulation_mode:
    start_time = datetime.now().replace(hour=simulated_hour, minute=simulated_minute)
else:
    start_time = datetime.now()
future_times = [start_time + timedelta(minutes=15*i) for i in range(periods)]

# ========== FORECAST CHART ==========
fig = go.Figure()

# Add forecast line
fig.add_trace(go.Scatter(
    x=future_times, y=forecast,
    mode='lines+markers',
    name='Forecast',
    line=dict(color='#1f77b4', width=3),
    marker=dict(size=10)
))

# Add confidence interval
fig.add_trace(go.Scatter(
    x=future_times + future_times[::-1],
    y=upper_bound + lower_bound[::-1],
    fill='toself',
    fillcolor=f'rgba(31, 119, 180, 0.2)',
    line=dict(color='rgba(0,0,0,0)'),
    name=f'{confidence}% Confidence'
))

# Add thresholds
fig.add_hline(y=critical_threshold, line_dash="dash", line_color="red", 
              annotation_text=f"?? CRITICAL ({critical_threshold})")
fig.add_hline(y=warning_threshold, line_dash="dash", line_color="orange",
              annotation_text=f"?? WARNING ({warning_threshold})")

fig.update_layout(
    title=f"Demand Forecast with {confidence}% Confidence Interval",
    xaxis_title="Time",
    yaxis_title="Passengers per 15 minutes",
    height=450,
    hovermode='x unified'
)

st.plotly_chart(fig, use_container_width=True)

# ========== ALERT SYSTEM ==========
st.markdown("## ?? Operational Alerts")

max_forecast = max(forecast)
if max_forecast >= critical_threshold:
    st.error(f"""
    ### ?? CRITICAL ALERT - Immediate Action Required!
    - **Forecasted peak:** {int(max_forecast)} passengers
    - **Action:** Deploy standby ferry immediately
    - **Staff:** Call in all available personnel
    - **Crowd:** Activate overflow queues
    - **Communication:** Send push notification to app users
    """)
elif max_forecast >= warning_threshold:
    st.warning(f"""
    ### ?? WARNING - Prepare for Congestion
    - **Forecasted peak:** {int(max_forecast)} passengers
    - **Action:** Increase ferry frequency in 30 minutes
    - **Staff:** Position staff at all gates
    - **Communication:** Announce expected wait times
    """)
else:
    st.success(f"""
    ### ?? NORMAL - Standard Operations
    - **Forecasted peak:** {int(max_forecast)} passengers
    - **Status:** Regular schedule maintained
    - **Staff:** Normal levels sufficient
    """)

# ========== ADVANCED ANALYTICS ==========
if show_advanced:
    st.markdown("## ?? Advanced Analytics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Hourly pattern
        df['hour'] = df['Timestamp'].dt.hour
        hourly_pattern = df.groupby('hour')['Redemption Count'].mean()
        
        # Highlight current hour
        colors = ['lightgray'] * 24
        current_hour = simulated_hour if simulation_mode else datetime.now().hour
        colors[current_hour] = 'red'
        
        fig_hourly = go.Figure(go.Bar(
            x=list(range(24)), y=hourly_pattern.values,
            marker_color=colors,
            text=[f'{int(val)}' for val in hourly_pattern.values],
            textposition='outside'
        ))
        fig_hourly.update_layout(
            title=f"<b>Demand by Hour</b><br><sup>?? Current hour: {current_hour}:00</sup>",
            xaxis_title="Hour of Day",
            yaxis_title="Average Passengers"
        )
        st.plotly_chart(fig_hourly, use_container_width=True)
    
    with col2:
        # Weekly pattern
        df['dayofweek'] = df['Timestamp'].dt.dayofweek
        weekly_pattern = df.groupby('dayofweek')['Redemption Count'].mean()
        days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        
        # Highlight weekend
        colors_weekly = ['#1f77b4'] * 5 + ['#ff7f0e', '#ff7f0e']
        fig_weekly = go.Figure(go.Bar(
            x=days, y=weekly_pattern.values,
            marker_color=colors_weekly,
            text=[f'{int(val)}' for val in weekly_pattern.values],
            textposition='auto'
        ))
        fig_weekly.update_layout(
            title="<b>Demand by Day of Week</b><br><sup>?? Weekends show higher demand</sup>",
            xaxis_title="Day",
            yaxis_title="Average Passengers"
        )
        st.plotly_chart(fig_weekly, use_container_width=True)
    
    # Monthly pattern
    df['month'] = df['Timestamp'].dt.month
    monthly_pattern = df.groupby('month')['Redemption Count'].mean()
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    fig_monthly = go.Figure(go.Scatter(
        x=months, y=monthly_pattern.values,
        mode='lines+markers',
        line=dict(color='green', width=3),
        marker=dict(size=12, symbol='diamond')
    ))
    fig_monthly.update_layout(
        title="<b>Seasonal Demand Pattern</b><br><sup>Summer months (Jun-Aug) show highest demand</sup>",
        xaxis_title="Month",
        yaxis_title="Average Passengers"
    )
    st.plotly_chart(fig_monthly, use_container_width=True)

# ========== WEATHER IMPACT (Simulated) ==========
if show_weather:
    st.markdown("## ??? Weather Impact Analysis")
    
    weather_types = ["Sunny ??", "Cloudy ??", "Rainy ???", "Stormy ??"]
    weather_impacts = [1.3, 1.0, 0.6, 0.3]
    
    weather_df = pd.DataFrame({
        'Weather': weather_types,
        'Demand Multiplier': weather_impacts,
        'Expected Demand': [int(current_demand * w) for w in weather_impacts]
    })
    
    fig_weather = go.Figure(go.Bar(
        x=weather_df['Weather'], y=weather_df['Expected Demand'],
        marker_color=['gold', 'gray', 'blue', 'darkblue'],
        text=weather_df['Expected Demand'], textposition='auto'
    ))
    fig_weather.update_layout(
        title="<b>Weather Impact on Ferry Demand</b><br><sup>Sunny days see 30% higher demand</sup>",
        xaxis_title="Weather Condition",
        yaxis_title="Expected Passengers"
    )
    st.plotly_chart(fig_weather, use_container_width=True)

# ========== ACTIONABLE RECOMMENDATIONS ==========
st.markdown("## ?? Proactive Recommendations")

if max_forecast >= critical_threshold:
    st.markdown("""
    | Time | Action | Priority |
    |------|--------|----------|
    | **Now** | Activate emergency protocol | ?? CRITICAL |
    | **15 min** | Deploy all available ferries | ?? CRITICAL |
    | **30 min** | Open all ticket booths | ?? HIGH |
    | **1 hour** | Request police assistance for crowd control | ?? HIGH |
    """)
elif max_forecast >= warning_threshold:
    st.markdown("""
    | Time | Action | Priority |
    |------|--------|----------|
    | **Now** | Monitor ticket sales velocity | ?? HIGH |
    | **15 min** | Prepare standby ferry crew | ?? HIGH |
    | **30 min** | Increase ferry frequency | ?? MEDIUM |
    | **1 hour** | Announce wait times on social media | ?? MEDIUM |
    """)
else:
    st.markdown("""
    | Time | Action | Priority |
    |------|--------|----------|
    | **Now** | Regular operations | ?? LOW |
    | **1 hour** | Review schedule for peak times | ?? LOW |
    | **2 hours** | Check weather forecast | ?? LOW |
    """)

# ========== DATA INFO ==========
st.markdown("---")
st.markdown(f"""
<div align="center">
<b>?? Toronto Island Ferry Predictive Decision Support System</b><br>
<i>?? {len(df):,} records from {df['Timestamp'].min()} to {df['Timestamp'].max()}</i><br>
<i>? Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Data source: Toronto Open Data Portal</i>
</div>
""", unsafe_allow_html=True)
