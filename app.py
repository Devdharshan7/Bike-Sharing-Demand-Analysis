
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Bike Sharing Demand",
    page_icon="🚲",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("bike_model_compressed.joblib")

model = joblib.load("bike_model_compressed.joblib")

# Dashboard title
st.title("Bike Sharing Demand Analysis")
st.subheader("Machine Learning Based Demand Forecasting")
st.markdown("---")

st.header("Bike Rental Demand Prediction")

st.write("Enter the details below to predict hourly bike rentals.")

# Input fields
col1, col2 = st.columns(2)

with col1:
    season = st.selectbox("Season", [1, 2, 3, 4])
    year = st.selectbox("Year", [0, 1])
    month = st.slider("Month", 1, 12, 6)
    hour = st.slider("Hour", 0, 23, 12)
    holiday = st.selectbox("Holiday", [0, 1])
    weekday = st.selectbox("Weekday", list(range(7)))

with col2:
    workingday = st.selectbox("Working Day", [0, 1])
    weather = st.selectbox("Weather Situation", [1, 2, 3, 4])
    temperature = st.slider("Temperature (°C)", 0.0, 41.0, 20.0)
    feels_like = st.slider("Feels Like (°C)", 0.0, 50.0, 22.0)
    humidity = st.slider("Humidity (%)", 0.0, 100.0, 50.0)
    wind_speed = st.slider("Wind Speed (km/h)", 0.0, 67.0, 10.0)

# Prediction
if st.button("Predict Bike Rentals"):

    input_data = pd.DataFrame([[
        season, year, month, hour, holiday,
        weekday, workingday, weather,
        temperature, feels_like, humidity, wind_speed
    ]], columns=[
        "season", "yr", "mnth", "hr", "holiday",
        "weekday", "workingday", "weathersit",
        "temperature_c", "feels_like_c",
        "humidity_percent", "wind_speed_kmh"
    ])

    prediction = model.predict(input_data)[0]

    st.success(
        f"Predicted Bike Rentals: {max(0, round(prediction))}"
    )

st.markdown("---")

st.header("Project Information")

c1, c2, c3 = st.columns(3)

c1.metric("Dataset", "UCI Bike Sharing")
c2.metric("Models", "2")
c3.metric("Forecast", "Hourly Demand")

st.write(
    "Models used: Linear Regression and Random Forest Regression."
)
# Historical Demand Analysis
st.markdown("---")
st.header("Historical Bike Rental Analysis")

# Load cleaned dataset
@st.cache_data
def load_data():
    return pd.read_csv("data/bikes_clean.csv")

data = load_data()

# Hourly demand
st.subheader("Average Bike Rentals by Hour")
hourly = data.groupby("hr")["cnt"].mean()
st.line_chart(hourly)

# Monthly demand
st.subheader("Monthly Bike Rental Demand")
monthly = data.groupby("mnth")["cnt"].mean()
st.bar_chart(monthly)

# User type comparison
st.subheader("Registered vs Casual Users")
user_data = pd.DataFrame({
    "User Type": ["Registered", "Casual"],
    "Total Rentals": [
        data["registered"].sum(),
        data["casual"].sum()
    ]
})
st.bar_chart(user_data.set_index("User Type"))

# Weather impact
st.subheader("Weather Impact on Bike Rentals")
weather_data = data.groupby("weather_name")["cnt"].mean()
st.bar_chart(weather_data)
