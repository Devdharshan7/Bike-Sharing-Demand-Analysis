# Bike Sharing Demand Analysis & Forecasting

## Project Overview
This project analyzes bike-sharing rental data and uses Machine Learning to predict hourly bike rental demand.

## Dataset
- **Source:** UCI Machine Learning Repository
- **Dataset:** Bike Sharing Dataset
- **Location:** Washington, D.C.
- **Period:** 2011–2012
- **Files:** `hour.csv` and `day.csv`

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Project Workflow
1. Data Collection
2. Data Cleaning and Preparation
3. Exploratory Data Analysis (EDA)
4. Machine Learning Model Development
5. Interactive Streamlit Dashboard
6. Final Analysis and Recommendations

## Machine Learning Models
- Linear Regression
- Random Forest Regression

Models are evaluated using MAE, RMSE, and R² score.

## Dashboard Features
- Hourly bike rental prediction
- Average rentals by hour
- Monthly demand analysis
- Registered vs Casual user comparison
- Weather impact analysis

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
streamlit run app.py
```

## Project Structure

```text
Bike-Sharing-Demand-Analysis/
├── data/
│   ├── hour.csv
│   ├── day.csv
│   └── bikes_clean.csv
├── notebooks/
│   └── bike_analysis.ipynb
├── bike_model.joblib
├── app.py
├── requirements.txt
└── README.md
```

## Dataset Reference
Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository.

https://doi.org/10.24432/C5W894