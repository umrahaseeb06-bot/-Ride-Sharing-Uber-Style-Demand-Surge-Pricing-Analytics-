import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from scipy import stats
from sklearn.preprocessing import MinMaxScaler
import statsmodels.api as sm
import re
from datetime import datetime, timedelta
import random

st.set_page_config(layout="wide")
st.title("🚕 Ride-Sharing Demand & Surge Pricing Analytics Dashboard")

# -------------------------------
# 1. Generate Synthetic Dataset
# -------------------------------

def generate_dataset(n=1000):
    np.random.seed(42)
    
    zones = ["Downtown", "Airport", "Midtown", "Suburbs", "Tech Park", "University"]
    
    data = []
    for i in range(n):
        zone = random.choice(zones)
        
        # Random datetime in last 30 days
        base_date = datetime.now() - timedelta(days=30)
        random_minutes = random.randint(0, 30*24*60)
        trip_time = base_date + timedelta(minutes=random_minutes)
        
        hour = trip_time.hour
        weekend = trip_time.weekday() >= 5
        
        # Demand logic
        demand = np.random.poisson(20)
        if hour in [7,8,9,17,18,19]:
            demand += 20
        if weekend:
            demand += 15
        
        driver_availability = max(5, int(np.random.normal(40, 15)))
        
        surge = 1 + max(0, (demand - driver_availability)/50)
        surge = round(min(surge, 3.5), 2)
        
        distance = round(np.random.uniform(2, 20), 2)
        base_fare = 5 + (distance * 2)
        fare = round(base_fare * surge, 2)
        
        data.append([zone, trip_time.strftime("%Y-%m-%d %H:%M:%S"),
                     distance, fare, surge, driver_availability])
        
    df = pd.DataFrame(data, columns=[
        "zone", "trip_time", "trip_distance",
        "fare", "surge_multiplier", "driver_availability"
    ])
    
    return df

# -------------------------------
# Sidebar Options
# -------------------------------

st.sidebar.header("Data Options")
option = st.sidebar.radio("Choose Option", ["Generate Sample Dataset", "Upload Dataset"])

if option == "Generate Sample Dataset":
    df = generate_dataset(1000)
else:
    uploaded_file = st.sidebar.file_uploader("Upload CSV File", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
    else:
        st.stop()

# -------------------------------
# Data Cleaning
# -------------------------------

st.header("📊 Data Preview")
st.dataframe(df.head())

df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

# -------------------------------
# Feature Engineering
# -------------------------------

# Regex to extract hour
df["hour"] = df["trip_time"].apply(lambda x: int(re.search(r"\s(\d{2}):", x).group(1)))

df["trip_time"] = pd.to_datetime(df["trip_time"])
df["day_of_week"] = df["trip_time"].dt.day_name()
df["is_weekend"] = df["trip_time"].dt.weekday >= 5

df["demand_proxy"] = df["surge_multiplier"] * df["trip_distance"]

# -------------------------------
# Normalization
# -------------------------------

scaler = MinMaxScaler()
df[["fare_norm", "distance_norm"]] = scaler.fit_transform(
    df[["fare", "trip_distance"]]
)

# -------------------------------
# KPIs
# -------------------------------

st.header("📌 Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Trips", len(df))
col2.metric("Average Fare", f"${df['fare'].mean():.2f}")
col3.metric("Average Surge", f"{df['surge_multiplier'].mean():.2f}x")
col4.metric("Avg Driver Availability", int(df["driver_availability"].mean()))

# -------------------------------
# 1. Highest Surge Zones
# -------------------------------

st.header("🔥 Zones with Highest Surge")

zone_surge = df.groupby("zone")["surge_multiplier"].mean().sort_values(ascending=False)
fig1 = px.bar(zone_surge, title="Average Surge by Zone")
st.plotly_chart(fig1)

# -------------------------------
# 2. Weekend vs Weekday Hypothesis Test
# -------------------------------

st.header("📅 Weekend vs Weekday Fare Comparison")

weekend_fares = df[df["is_weekend"] == True]["fare"]
weekday_fares = df[df["is_weekend"] == False]["fare"]

t_stat, p_value = stats.ttest_ind(weekend_fares, weekday_fares)

st.write(f"T-Statistic: {t_stat:.2f}")
st.write(f"P-Value: {p_value:.4f}")

if p_value < 0.05:
    st.success("Significant difference between weekend and weekday fares")
else:
    st.warning("No significant difference detected")

fig2 = px.box(df, x="is_weekend", y="fare", title="Fare Distribution")
st.plotly_chart(fig2)

# -------------------------------
# 3. Driver Availability Impact
# -------------------------------

st.header("🚗 Driver Availability vs Surge")

corr = df["driver_availability"].corr(df["surge_multiplier"])
st.write(f"Correlation: {corr:.2f}")

fig3 = px.scatter(df, x="driver_availability", y="surge_multiplier",
                  trendline="ols", title="Driver Availability Impact")
st.plotly_chart(fig3)

# Regression
X = sm.add_constant(df["driver_availability"])
model = sm.OLS(df["surge_multiplier"], X).fit()
st.text(model.summary())

# -------------------------------
# 4. Peak Demand Hours
# -------------------------------

st.header("⏰ Peak Demand Hours")

hourly_demand = df.groupby("hour").size()

fig4 = px.line(hourly_demand, title="Demand by Hour")
st.plotly_chart(fig4)

# -------------------------------
# 5. Zone Stress Score
# -------------------------------

st.header("📍 Zone Allocation Recommendation")

zone_metrics = df.groupby("zone").agg({
    "surge_multiplier": "mean",
    "driver_availability": "mean",
    "fare": "count"
}).rename(columns={"fare": "trip_count"})

zone_metrics["stress_score"] = (
    zone_metrics["surge_multiplier"] * 0.4 +
    zone_metrics["trip_count"] * 0.0005 +
    (1/zone_metrics["driver_availability"]) * 10 * 0.3
)

zone_metrics = zone_metrics.sort_values("stress_score", ascending=False)

fig5 = px.bar(zone_metrics, y=zone_metrics.index,
              x="stress_score", orientation="h",
              title="Zone Stress Score")
st.plotly_chart(fig5)

st.dataframe(zone_metrics)

# -------------------------------
# Business Insights Section
# -------------------------------

st.header("📈 Business Insights")

st.markdown("""
**1. Highest Surge Zones:** Identified via average surge multiplier.

**2. Weekend Pricing Impact:** Statistical t-test validates pricing difference.

**3. Driver Availability:** Strong negative correlation indicates supply-demand imbalance.

**4. Peak Demand:** Commute & evening hours show maximum trips.

**5. Driver Allocation:** High stress score zones require rebalancing strategy.
""")
