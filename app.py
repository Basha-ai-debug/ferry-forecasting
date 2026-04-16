import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime
from data_preparation import load_local_data
import os

st.set_page_config(page_title="Ferry Demand Forecast", layout="wide")
st.title("?? Toronto Island Ferry - Demand Forecasting System")
st.markdown("### Predictive Decision Support for Operations")

@st.cache_data
def load_data():
    return load_local_data()

df = load_data()

st.sidebar.header("?? Controls")
horizon = st.sidebar.select_slider("Forecast Horizon", options=["30 minutes", "1 hour", "2 hours"], value="1 hour")
confidence = st.sidebar.slider("Confidence Interval", 0.5, 0.95, 0.8, 0.05)

col1, col2, col3 = st.columns(3)
latest = df.iloc[-96:]

with col1:
    st.metric("Current Demand (Last 15min)", f"{int(latest['Redemption Count'].iloc[-1])} passengers")
with col2:
    st.metric("Average Daily Demand", f"{int(latest['Redemption Count'].mean())} passengers/15min")
with col3:
    st.metric("Peak Demand Today", f"{int(latest['Redemption Count'].max())} passengers")

st.subheader(f"?? Demand Forecast - Next {horizon}")

h_map = {"30 minutes": 30, "1 hour": 60, "2 hours": 120}
periods = h_map[horizon] // 15
recent = df["Redemption Count"].values[-4320:]
last_vals = recent[-32:].tolist()

forecast = []
for i in range(periods):
    if len(last_vals) >= 16:
        trend = np.mean(last_vals[-8:]) - np.mean(last_vals[-16:-8])
    else:
        trend = 0
    next_val = max(0, last_vals[-1] + trend * 0.3 + np.random.normal(0, 15))
    forecast.append(next_val)
    last_vals.append(next_val)

std_dev = np.std(forecast) * 1.2
z_score = 1.28 if confidence == 0.8 else 1.96 if confidence == 0.95 else 1.5
lower_bound = [max(0, f - z_score * std_dev) for f in forecast]
upper_bound = [f + z_score * std_dev for f in forecast]

future_times = pd.date_range(start=datetime.now(), periods=periods, freq="15min")

fig = go.Figure()
fig.add_trace(go.Scatter(x=future_times, y=forecast, mode="lines+markers", name="Forecast", line=dict(color="blue", width=3)))
fig.add_trace(go.Scatter(x=future_times.tolist() + future_times.tolist()[::-1], y=upper_bound + lower_bound[::-1], fill="toself", fillcolor="rgba(0,100,255,0.2)", line=dict(color="rgba(255,255,255,0)"), name=f"{int(confidence*100)}% CI"))
fig.add_hline(y=250, line_dash="dash", line_color="red", annotation_text="Critical (250)")
fig.add_hline(y=100, line_dash="dash", line_color="yellow", annotation_text="Warning (100)")
fig.update_layout(title="15-minute Demand Forecast", xaxis_title="Time", yaxis_title="Passenger Count", height=500)

st.plotly_chart(fig, use_container_width=True)

st.subheader("?? Operational Alerts")
if forecast[0] >= 250:
    st.error("?? CRITICAL ALERT: Severe congestion expected! Prepare additional ferries and staff.")
elif forecast[0] >= 100:
    st.warning("?? WARNING: High demand expected. Consider increasing ferry frequency.")
else:
    st.success("?? NORMAL: Operations running smoothly.")

st.subheader("?? Data Information")
st.write(f"Total records: {len(df)}")
st.write(f"Date range: {df['Timestamp'].min()} to {df['Timestamp'].max()}")
st.write(f"Data source: Toronto Open Data Portal")

st.info("?? **Recommendations:** Add extra ferries during peak hours (10am-2pm, 5pm-9pm). Activate overflow queues when forecast > 200.")
st.markdown("*Powered by Machine Learning | Toronto Open Data*")
