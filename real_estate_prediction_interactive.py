# Real Estate Price Prediction Interactive Script
# Author: Your Name
# Date: 2025-10-21

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# -----------------------------
# Step 1: Load Dataset
# -----------------------------
try:
    data = pd.read_csv('real_estate_data.csv')  # Replace with your CSV if available
    print("CSV file loaded successfully!")
except FileNotFoundError:
    print("CSV file not found! Using dummy dataset for testing...")
    data = pd.DataFrame({
        'Area': [50, 60, 70, 80, 90, 100, 110, 120, 130, 140],
        'Bedrooms': [1, 1, 2, 2, 2, 3, 3, 3, 4, 4],
        'Bathrooms': [1, 1, 1, 2, 2, 2, 3, 3, 3, 4],
        'Price': [100, 120, 140, 160, 180, 200, 220, 240, 260, 280]
    })

print("\nDataset Head:")
print(data.head())

# -----------------------------
# Step 2: Prepare Features and Target
# -----------------------------
features = ['Area', 'Bedrooms', 'Bathrooms']
target = 'Price'

X = data[features]
y = data[target]

# -----------------------------
# Step 3: Preprocessing
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# -----------------------------
# Step 4: Train Model
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------
# Step 5: Evaluate Model
# -----------------------------
y_pred = model.predict(X_test)
print("\nModel Evaluation:")
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# Feature coefficients
coefficients = pd.DataFrame({
    'Feature': features,
    'Coefficient': model.coef_
})
print("\nFeature Coefficients:")
print(coefficients)

plt.figure(figsize=(6,4))
plt.bar(features, model.coef_)
plt.title("Feature Coefficients")
plt.show()

# -----------------------------
# Step 6: Interactive Prediction
# -----------------------------
print("\n--- Interactive Price Prediction ---")

while True:
    try:
        area = float(input("Enter Area (in square meters): "))
        bedrooms = int(input("Enter number of Bedrooms: "))
        bathrooms = int(input("Enter number of Bathrooms: "))

        new_house = pd.DataFrame({
            'Area': [area],
            'Bedrooms': [bedrooms],
            'Bathrooms': [bathrooms]
        })

        new_house_scaled = scaler.transform(new_house)
        predicted_price = model.predict(new_house_scaled)
        print(f"Predicted Price: {predicted_price[0]:.2f}")

    except ValueError:
        print("Invalid input! Please enter numeric values only.")

    cont = input("Do you want to predict another house? (y/n): ").lower()
    if cont != 'y':
        print("Exiting Interactive Prediction. Goodbye!")
        break