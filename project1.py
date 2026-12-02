
# ============================================================
# PROJECT 1: BIKE-SHARING DEMAND ANALYSIS
# Data Collection, Cleaning and Exploratory Data Analysis
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------------------------
# 1. IMPORT AND SETUP
# ------------------------------------------------------------

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 5)

print("=" * 60)
print("BIKE-SHARING DEMAND ANALYSIS")
print("=" * 60)

# ------------------------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------------------------

try:
    df = pd.read_csv("hour.csv")
    print("\nDataset loaded from hour.csv")

except FileNotFoundError:
    from ucimlrepo import fetch_ucirepo

    print("\nDownloading dataset from UCI Repository...")
    dataset = fetch_ucirepo(id=275)
    df = dataset.data.original.copy()

    print("Dataset downloaded successfully!")

print("\nDataset Shape:", df.shape)

# ------------------------------------------------------------
# 3. UNDERSTAND THE DATA
# ------------------------------------------------------------

print("\nFirst Five Records:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe().round(2))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

# Check total rides
print(
    "\nCount Validation (cnt = casual + registered):",
    (df["cnt"] == df["casual"] + df["registered"]).all()
)

# ------------------------------------------------------------
# 4. DATA CLEANING
# ------------------------------------------------------------

# Remove duplicate records
df = df.drop_duplicates().copy()

# Convert date column
df["dteday"] = pd.to_datetime(df["dteday"])

# Convert scaled values into readable units
df["temp_c"] = df["temp"] * 41
df["feels_like_c"] = df["atemp"] * 50
df["humidity_pct"] = df["hum"] * 100
df["wind_speed"] = df["windspeed"] * 67

# Convert numerical codes into labels
season_names = {
    1: "Spring",
    2: "Summer",
    3: "Fall",
    4: "Winter"
}

weather_names = {
    1: "Clear",
    2: "Mist/Cloudy",
    3: "Light Rain/Snow",
    4: "Heavy Rain/Snow"
}

df["season_name"] = df["season"].map(season_names)
df["weather"] = df["weathersit"].map(weather_names)

# Working day / weekend classification
df["day_type"] = np.where(
    df["workingday"] == 1,
    "Working Day",
    "Weekend/Holiday"
)

# Add readable year and month names
df["year"] = df["yr"].map({0: 2011, 1: 2012})

df["month_name"] = df["dteday"].dt.month_name()

df["day_name"] = df["dteday"].dt.day_name()

# Create date and datetime columns
df["date"] = df["dteday"].dt.date

df["datetime"] = (
    df["dteday"]
    + pd.to_timedelta(df["hr"], unit="h")
)

# ------------------------------------------------------------
# 5. DATA QUALITY CHECKS
# ------------------------------------------------------------

print("\nDATA QUALITY REPORT")

print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Records:", df.duplicated().sum())

# Check missing hourly records
expected_hours = (
    (df["dteday"].max() - df["dteday"].min()).days + 1
) * 24

actual_hours = df[["date", "hr"]].drop_duplicates().shape[0]

print("Expected Hourly Records:", expected_hours)
print("Available Hourly Records:", actual_hours)
print("Missing Hourly Records:", expected_hours - actual_hours)

# Save cleaned dataset
df.to_csv("bikes_clean.csv", index=False)

print("\nCleaned dataset saved as bikes_clean.csv")

# ------------------------------------------------------------
# 6. KEY PERFORMANCE INDICATORS (KPIs)
# ------------------------------------------------------------

daily = df.groupby("date").agg(
    rides=("cnt", "sum"),
    casual=("casual", "sum"),
    registered=("registered", "sum")
)

total_rides = df["cnt"].sum()
average_daily_rides = daily["rides"].mean()

casual_share = df["casual"].sum() / total_rides

yearly_rides = df.groupby("year")["cnt"].sum()

yearly_growth = (
    yearly_rides.loc[2012] / yearly_rides.loc[2011]
) - 1

busiest_hour = df.groupby("hr")["cnt"].mean().idxmax()

print("\nKEY PERFORMANCE INDICATORS")

print("Total Rides:", f"{total_rides:,}")
print("Average Rides Per Day:", round(average_daily_rides, 2))
print("Casual Rider Share:", f"{casual_share:.2%}")
print("Yearly Growth (2011 to 2012):", f"{yearly_growth:.2%}")
print("Busiest Hour:", str(busiest_hour) + ":00")

print(
    "Busiest Day:",
    daily["rides"].idxmax(),
    daily["rides"].max()
)

print(
    "Quietest Day:",
    daily["rides"].idxmin(),
    daily["rides"].min()
)

# ------------------------------------------------------------
# 7. EXPLORATORY DATA ANALYSIS (EDA)
# ------------------------------------------------------------

# Chart 1: Average rides by hour and day type
plt.figure(figsize=(11, 5))

sns.lineplot(
    data=df,
    x="hr",
    y="cnt",
    hue="day_type",
    marker="o",
    errorbar=None
)

plt.title("Average Bike Rides: Working Days vs Weekends")
plt.xlabel("Hour of Day")
plt.ylabel("Average Rides")
plt.xticks(range(0, 24, 2))
plt.tight_layout()
plt.show()

# Chart 2: Casual vs Registered Riders
rider_data = df.groupby("hr")[
    ["casual", "registered"]
].mean()

rider_data.plot(
    kind="line",
    marker="o",
    figsize=(11, 5)
)

plt.title("Casual vs Registered Riders by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Rides")
plt.tight_layout()
plt.show()

# Chart 3: Monthly Bike Demand
monthly = df.groupby("month_name")["cnt"].mean()

month_order = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

monthly = monthly.reindex(month_order)

monthly.plot(kind="bar", figsize=(11, 5))

plt.title("Average Bike Rentals by Month")
plt.xlabel("Month")
plt.ylabel("Average Rides")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Chart 4: Seasonal Bike Demand
sns.barplot(
    data=df,
    x="season_name",
    y="cnt",
    order=["Spring", "Summer", "Fall", "Winter"],
    errorbar=None
)

plt.title("Average Bike Rentals by Season")
plt.xlabel("Season")
plt.ylabel("Average Rides")
plt.tight_layout()
plt.show()

# Chart 5: Weather vs Bike Demand
sns.barplot(
    data=df,
    x="weather",
    y="cnt",
    errorbar=None
)

plt.title("Effect of Weather on Bike Rentals")
plt.xlabel("Weather")
plt.ylabel("Average Rides")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

# Chart 6: Temperature vs Bike Demand
plt.figure(figsize=(10, 5))

sns.scatterplot(
    data=df,
    x="temp_c",
    y="cnt",
    alpha=0.3
)

plt.title("Temperature vs Bike Rentals")
plt.xlabel("Temperature (Celsius)")
plt.ylabel("Total Rides")
plt.tight_layout()
plt.show()

# Chart 7: Weekday vs Bike Demand
weekday_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

sns.barplot(
    data=df,
    x="day_name",
    y="cnt",
    order=weekday_order,
    errorbar=None
)

plt.title("Average Bike Rentals by Weekday")
plt.xlabel("Day")
plt.ylabel("Average Rides")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# Chart 8: Hourly Demand Heatmap
heatmap_data = df.pivot_table(
    index="day_name",
    columns="hr",
    values="cnt",
    aggfunc="mean"
)

heatmap_data = heatmap_data.reindex(weekday_order)

plt.figure(figsize=(14, 6))

sns.heatmap(
    heatmap_data,
    cmap="YlGnBu",
    linewidths=0.2
)

plt.title("Bike Rental Demand: Weekday vs Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Day of Week")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 8. CORRELATION ANALYSIS
# ------------------------------------------------------------

correlation = df[
    ["temp_c", "feels_like_c", "humidity_pct",
     "wind_speed", "cnt"]
].corr()

plt.figure(figsize=(9, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Between Weather and Bike Demand")
plt.tight_layout()
plt.show()

print("\nCorrelation with Bike Rentals:")
print(correlation["cnt"].sort_values(ascending=False))

# ------------------------------------------------------------
# 9. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("PROJECT 1 COMPLETED SUCCESSFULLY")
print("=" * 60)

print("Dataset Records:", len(df))
print("Total Bike Rides:", f"{total_rides:,}")
print("Average Daily Rides:", round(average_daily_rides, 2))
print("Busiest Hour:", str(busiest_hour) + ":00")
print("Yearly Growth:", f"{yearly_growth:.2%}")

print("\nOutput File: bikes_clean.csv")
print("EDA Charts: 9")
print("\nData analysis and visualization completed!")
