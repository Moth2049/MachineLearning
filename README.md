# Hypnos - Sleep Quality Prediction System

## Project Overview

**Hypnos** is a machine learning application that predicts sleep quality scores based on environmental and temporal factors. The system uses an ensemble learning approach (Stacking Regressor with XGBoost) to provide accurate sleep quality predictions, helping users understand how their sleep environment affects their sleep quality.

The application features a user-friendly Streamlit web interface where users can input their sleep parameters and receive predictions along with personalized recommendations for improving sleep quality.

---

## Required Libraries

### Core ML & Data Processing
- **pandas** - Data manipulation and analysis
- **numpy** - Numerical computing
- **scikit-learn** - Machine learning algorithms and preprocessing
  - `train_test_split` - Data splitting
  - `StackingRegressor` - Ensemble stacking
  - `DecisionTreeRegressor` - Decision tree model
  - `MLPRegressor` - Neural network model
  - `RandomForestRegressor` - Random forest model
  - `Lasso` - Lasso regression
  - `StandardScaler` - Feature scaling
  - `mean_squared_error` - Model evaluation

### XGBoost & Visualization
- **xgboost** - XGBoost gradient boosting framework (used as meta-learner)
- **matplotlib** - Data visualization (used in training notebook)

### Web Interface
- **streamlit** - Interactive web application framework

### Additional
- **decimal** - Decimal arithmetic (imported but not actively used)
- **random** - Random number generation

---

## Installation Guide

### Prerequisites
- Python 3.7 or higher
- pip (Python package manager)

### Installation Steps

1. **Clone/Download the project** to your local machine

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install required packages**:
   ```bash
   pip install streamlit pandas numpy scikit-learn xgboost matplotlib
   ```

   Or use requirements file (if available):
   ```bash
   pip install -r requirements.txt
   ```

---

## Project File Structure

```
MachineLearning/
│
├── appstreamlit.py        # Main Streamlit web application
├── Train.ipynb            # Jupyter notebook for model training and evaluation
├── Data.csv              # Training data file (example: Data.csv, ML2.csv, etc.)
└── README.md             # This documentation file
```

---

## Data Format

### CSV File Requirements

The CSV file should contain the following columns:

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| Time to sleep | String (HH:MM) | Time user goes to bed | "22:00" |
| Time of sleep | String (HH:MM) | Total sleep duration | "8:30" |
| Temp | Float | Room temperature in Celsius | 25.5 |
| Humidity | Float | Room humidity percentage | 65.0 |
| Lux | Float | Light intensity level | 5.0 |
| Sleep score | Integer | Sleep quality score (0-100) | 85 |

### Example Data
```csv
Time to sleep,Time of sleep,Temp,Humidity,Lux,Sleep score
22:00,8:00,24.93,77.24,0.14,84
23:00,7:30,26.05,85.62,0.35,76
0:30,8:15,25.31,80.39,0.15,71
```

---

## Code Documentation

### 1. **Time Normalization Function**

```python
def normalize_time(time_str):
    """
    Converts time string (HH:MM format) to normalized value between 0-1
    
    Args:
        time_str (str): Time in HH:MM format (e.g., "22:00")
    
    Returns:
        float: Normalized time value (0.0 to 1.0)
    
    Example:
        normalize_time("12:00") returns 0.5  # Noon is middle of day
        normalize_time("0:00") returns 0.0   # Midnight is start of day
    """
    hours, minutes = map(int, time_str.split(':'))
    normalized_time = (hours * 60 + minutes) / 1440  # 1440 = 24*60 minutes
    return normalized_time
```

### 2. **Data Loading & Preprocessing**

```python
# Load CSV data
df = pd.read_csv(csv_file)

# Convert time columns to strings
df['Time to sleep'] = df['Time to sleep'].astype(str)
df['Time of sleep'] = df['Time of sleep'].astype(str)

# Normalize time features to 0-1 range
df['Feature 1'] = df['Time to sleep'].apply(normalize_time)
df['Feature 2'] = df['Time of sleep'].apply(normalize_time)

# Standardize non-time features (Temp, Humidity, Lux)
scaler = StandardScaler()
df[non_time_features] = scaler.fit_transform(df[non_time_features])

# Set target variable
df['Target'] = df['Sleep score']
```

### 3. **Machine Learning Model**

#### Base Models (Level 0)
The system uses 4 base models:
- **Decision Tree Regressor** - Captures non-linear relationships
- **Neural Network (MLP)** - Learns complex patterns with 2 hidden layers (100, 50)
- **Random Forest** - Ensemble of decision trees (100 estimators)
- **Lasso Regression** - Linear model with regularization (alpha=0.5)

#### Meta-Learner (Level 1)
- **XGBoost Regressor** - Combines base model predictions with:
  - Objective: `reg:squarederror` (regression with squared error)
  - 100 estimators
  - Learning rate: 0.1
  - Max depth: 3

#### Stacking Ensemble
```python
stacking_model = StackingRegressor(
    estimators=base_models,
    final_estimator=xgb.XGBRegressor(...)
)

# Train the model
stacking_model.fit(X_train, y_train)

# Make predictions
y_pred = stacking_model.predict(X_test)
```

### 4. **Input Features**

The model uses 5 input features:
1. **Feature 1**: Normalized "Time to sleep" (bedtime)
2. **Feature 2**: Normalized "Time of sleep" (sleep duration)
3. **Temp**: Standardized room temperature
4. **Humidity**: Standardized room humidity
5. **Lux**: Standardized light intensity

### 5. **Model Training**

```python
# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train stacking ensemble
stacking_model.fit(X_train, y_train)

# Evaluate
y_pred = stacking_model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
```

---

## How to Use the Application

### Running the Streamlit App

```bash
streamlit run appstreamlit.py
```

The application will open in your default browser at `http://localhost:8501`

### Using the Interface

1. **Enter Sleep Parameters**:
   - **Time To Bed**: Enter in HH:MM format (e.g., "22:00")
   - **Total Sleep**: Enter duration in HH:MM format (e.g., "8:00")
   - **Temperature**: Room temperature in Celsius (e.g., "25")
   - **Humidity**: Room humidity as percentage (e.g., "65")
   - **Lux**: Light intensity level (e.g., "10")

2. **Click "Go" Button**: Submits the form for prediction

3. **View Results**: 
   - Displays predicted sleep score (0-100)
   - If score ≤ 75, provides recommendations:
     - Ideal bedtime: 22:00 - 00:00
     - Recommended sleep duration: 7-8 hours
     - Optimal temperature: 24-26°C
     - Ideal humidity: 50-70%
     - Minimize light exposure

---

## Training Workflow (Jupyter Notebook)

The `Train.ipynb` notebook includes:

1. **Data Loading & Preprocessing**
2. **Feature Engineering**
   - Time normalization
   - Feature scaling
3. **Model Training**
   - Base model configuration
   - Stacking ensemble setup
4. **Model Evaluation**
   - Mean Squared Error calculation
   - R-squared score
   - Visualization: Actual vs. Predicted scatter plot

### Running the Notebook

```bash
jupyter notebook Train.ipynb
```

---

## Model Performance Metrics

The model is evaluated using:

- **Mean Squared Error (MSE)**: Measures average squared prediction errors
- **R-squared (R²)**: Indicates the proportion of variance explained (0-1 scale)

A scatter plot of Actual vs. Predicted values helps visualize model accuracy.

---

## Key Features

✅ **Ensemble Learning**: Combines multiple algorithms for robust predictions
✅ **Time Normalization**: Handles time-based features intelligently
✅ **Feature Scaling**: Normalizes different scales of input features
✅ **User-Friendly Interface**: Simple Streamlit web app
✅ **Personalized Recommendations**: Actionable advice for improving sleep
✅ **Modular Design**: Easy to extend and modify

---

## Troubleshooting

### Issue: "FileNotFoundError: No such file or directory: 'ML2.csv'"
**Solution**: Update the `csv_file` variable in the code to match your data file name:
```python
csv_file = 'Data.csv'  # or your actual file name
```

### Issue: "ValueError: invalid literal for int()"
**Solution**: Ensure time inputs follow HH:MM format (e.g., "22:00" not "22")

### Issue: Streamlit app won't start
**Solution**: 
- Verify all packages are installed: `pip install -r requirements.txt`
- Check Python version: `python --version` (should be 3.7+)
- Ensure you're in the correct directory containing `appstreamlit.py`

---

## Future Enhancements

- Model persistence (save/load trained models)
- Database integration for historical data
- Advanced visualizations and analytics
- Mobile app version
- Real-time sleep tracking integration
- Hyperparameter tuning and optimization
- Cross-validation for better evaluation

---

## License & Credits

This project is a machine learning application for sleep quality prediction research and educational purposes.

---

## Contact & Support

For questions or issues, please review the code documentation or modify parameters in the configuration sections.

**Last Updated**: June 2026
