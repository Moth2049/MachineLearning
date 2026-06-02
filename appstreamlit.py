import streamlit as st
import random
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import StackingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso
from decimal import Decimal
from sklearn.preprocessing import StandardScaler

# Normalize Time to 0-1
def normalize_time(time_str):
    # Split the time string into hours and minutes
    hours, minutes = map(int, time_str.split(':'))
    
    # Calculate the normalized time value
    normalized_time = (hours * 60 + minutes) / 1440
    
    return normalized_time

csv_file = 'Data.csv'  # Replace 'your_file.csv' with the actual file path
df = pd.read_csv(csv_file)

# Ensure the 'Time Column Name' is treated as a string column
df['Time to sleep'] = df['Time to sleep'].astype(str)
df['Time of sleep'] = df['Time of sleep'].astype(str)

# Assuming the CSV file has a column named 'time' containing time data as strings in HH:MM format
df['Feature 1'] = df['Time to sleep'].apply(normalize_time)
df['Feature 2'] = df['Time of sleep'].apply(normalize_time)

# Define non-time features
non_time_features = ['Temp', 'Humidity', 'Lux']
scaler = StandardScaler()
df[non_time_features] = scaler.fit_transform(df[non_time_features])

df['Target'] = df['Sleep score']

# Define the input features and target
X = df[['Feature 1', 'Feature 2', 'Temp', 'Humidity', 'Lux']].values
y = df['Target'].values

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create a list of base models (Decision Tree, Neural Network, KNN, Linear Regression, Naive Bayes, Gaussian Processes)
base_models = [
    ('decision_tree', DecisionTreeRegressor(random_state=42)),
    ('neural_network', MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)),
    ('random_forest', RandomForestRegressor(n_estimators=100, random_state=42)),
    ('lasso_regression', Lasso(alpha=0.5, random_state=42))
]

# Create the stacking ensemble model with XGBoost as the meta-regressor
stacking_model = StackingRegressor(estimators=base_models, final_estimator=xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42))

# Train the stacking model
stacking_model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = stacking_model.predict(X_test)

st.title('Hypnos')
# Create a text input box
TimeToSleep_input = st.text_input("Enter Time To Bed: (Example: 22:00)")
TimeOfSleep_input = st.text_input("Enter Total sleep: (Example: 9:00)")
Temperature_input = st.text_input("Enter Temperature: (Example: 25)")
Humidity_input = st.text_input("Enter Humidity: (Example: 50)")
Lux_input = st.text_input("Enter Lux: (Example: 10)")

if st.button("Go"):
    # Code to execute when the button is clicked
    st.write("You clicked the Go button!")
    FTEMP = float(Temperature_input)
    FHUMID = float(Humidity_input)
    FLUX = float(Lux_input)

    new_data_point = [normalize_time(TimeToSleep_input), normalize_time(TimeOfSleep_input), FTEMP, FHUMID, FLUX]
    prediction = stacking_model.predict(np.array([new_data_point]).reshape(1, -1))

    # Display the user's input
    st.write("You entered:", (f'Predicted Sleep Score: {prediction[0]:.2f}'))
    if prediction[0] <= 75:
        st.write('You should improved your bed quality by')
        st.write('1. Change your Bed time to around 22:00-0:00')
        st.write('2. Should have your total sleep time of 7-8 hours')
        st.write('3. Should lower your temperature down to 24-26 C')
        st.write('4. Should lower your humidity down to 50-70')
        st.write('5. Should lower your light down as you can')

