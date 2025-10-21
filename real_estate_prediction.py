# Real Estate Price Prediction Project
# Author: Your Name
# Date: 2025-10-21

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# -----------------------------
# Step 1: Load Dataset
# -----------------------------
# Replace 'real_estate_data.csv' with your dataset path
try:
    data = pd.read_csv('real_estate_data.csv')
except FileNotFoundError:
    print("CSV file not found! Using dummy dataset for testing...")
    # Dummy dataset
    data = pd.DataFrame({
        'Area': [50, 60, 70, 80, 90, 100, 110, 120, 130, 140],
        'Bedrooms': [1, 1, 2, 2, 2, 3, 3, 3, 4, 4],
        'Bathrooms': [1, 1, 1, 2, 2, 2, 3, 3, 3, 4],
        'Price': [100, 120, 140, 160, 180, 200, 220, 240, 260, 280]
    })

print("\nDataset Head:")
print(data.head())

# -----------------------------
# Step 2: Data Exploration
# -----------------------------
print("\nDataset Info:")
print(data.info())

print("\nDataset Description:")
print(data.describe())

# Check for missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Correlation heatmap
plt.figure(figsize=(8,6))
sns.heatmap(data.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

# -----------------------------
# Step 3: Feature Selection
# -----------------------------
# For simplicity, we'll use 'Area', 'Bedrooms', 'Bathrooms' as features
features = ['Area', 'Bedrooms', 'Bathrooms']
target = 'Price'

X = data[features]
y = data[target]

# -----------------------------
# Step 4: Data Preprocessing
# -----------------------------
# Optional: Scaling features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# -----------------------------
# Step 5: Model Training
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------
# Step 6: Predictions
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# Step 7: Evaluation
# -----------------------------
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nPredictions on Test Data:")
print(y_pred)
print("\nMean Squared Error:", mse)
print("R^2 Score:", r2)

# -----------------------------
# Step 8: Visualizations
# -----------------------------
# Actual vs Predicted Prices
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted Prices")
plt.show()

# Feature Importance (coefficients)
coefficients = pd.DataFrame({
    'Feature': features,
    'Coefficient': model.coef_
})
print("\nFeature Coefficients:")
print(coefficients)

plt.figure(figsize=(6,4))
sns.barplot(x='Feature', y='Coefficient', data=coefficients)
plt.title("Feature Coefficients")
plt.show()

# -----------------------------
# Step 9: Make New Predictions
# -----------------------------
# Example: Predict price for a new house
new_house = pd.DataFrame({
    'Area': [95],
    'Bedrooms': [3],
    'Bathrooms': [2]
})

new_house_scaled = scaler.transform(new_house)
predicted_price = model.predict(new_house_scaled)
print(f"\nPredicted price for new house: {predicted_price[0]}")