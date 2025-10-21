# Real Estate Price Prediction Interactive v2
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
csv_file = 'real_estate_data.csv'

try:
    data = pd.read_csv(csv_file)
    print(f"CSV file '{csv_file}' loaded successfully!")
except FileNotFoundError:
    print(f"CSV file '{csv_file}' not found! Using dummy dataset for testing...")
    data = pd.DataFrame({
        'Area': [50, 60, 70, 80, 90, 100, 110, 120, 130, 140],
        'Bedrooms': [1, 1, 2, 2, 2, 3, 3, 3, 4, 4],
        'Bathrooms': [1, 1, 1, 2, 2, 2, 3, 3, 3, 4],
        'Price': [100, 120, 140, 160, 180, 200, 220, 240, 260, 280]
    })

# -----------------------------
# Step 2: Features and Target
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
# Step 4: Train Linear Regression
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------
# Step 5: Evaluate Model
# -----------------------------
y_pred = model.predict(X_test)

print("\nModel Evaluation:")
print(f"Mean Squared Error: {mean_squared_error(y_test, y_pred):.2f}")
print(f"R² Score: {r2_score(y_test, y_pred):.2f}")

# Feature importance plot
plt.figure(figsize=(6,4))
plt.bar(features, model.coef_)
plt.title("Feature Coefficients")
plt.show()

# -----------------------------
# Step 6: Interactive Prediction
# -----------------------------
print("\n--- Interactive Price Prediction v2 ---")

while True:
    try:
        print("\nEnter house details:")
        area = float(input("  Area (sq meters): "))
        bedrooms = int(input("  Bedrooms: "))
        bathrooms = int(input("  Bathrooms: "))

        new_house = pd.DataFrame({
            'Area': [area],
            'Bedrooms': [bedrooms],
            'Bathrooms': [bathrooms]
        })

        new_house_scaled = scaler.transform(new_house)
        predicted_price = model.predict(new_house_scaled)
        print(f"\nPredicted Price: {predicted_price[0]:.2f}")

    except ValueError:
        print("Invalid input! Please enter numeric values only.")

    choice = input("\nDo you want to predict another house? (y/n): ").lower()
    if choice != 'y':
        print("Exiting Interactive Prediction v2. Goodbye!")
        break