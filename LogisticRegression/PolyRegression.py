import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Step 1: Load dataset
df = pd.read_csv("manufacturing.csv")

df.columns = df.columns.str.strip()

st.title("Manufacturing Quality Prediction")
st.header("Polynomial Regression")

st.write("Dataset Preview")
st.dataframe(df.head())

# Step 2: Select input and output columns
X = df[["Temperature (°C)", "Material Transformation Metric"]]
y = df["Quality Rating"]

# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Scale Temperature
scaler = StandardScaler()

X_train_temp = scaler.fit_transform(X_train[["Temperature (°C)"]])
X_test_temp = scaler.transform(X_test[["Temperature (°C)"]])

# Step 5: Generate polynomial features
poly = PolynomialFeatures(degree=7, include_bias=False)

X_train_poly = poly.fit_transform(X_train_temp)
X_test_poly = poly.transform(X_test_temp)

# Step 6: Add Material Transformation Metric
X_train_poly = np.hstack((
    X_train_poly,
    X_train[["Material Transformation Metric"]].values
))

X_test_poly = np.hstack((
    X_test_poly,
    X_test[["Material Transformation Metric"]].values
))

# Step 7: Scale all features
feature_scaler = StandardScaler()

X_train_scaled = feature_scaler.fit_transform(X_train_poly)
X_test_scaled = feature_scaler.transform(X_test_poly)

# Step 8: Train the model
model = LinearRegression()

model.fit(X_train_scaled, y_train)

# Step 9: Make predictions
y_pred = model.predict(X_test_scaled)

# Step 10: Check model performance
train_score = r2_score(y_train, model.predict(X_train_scaled))
test_score = r2_score(y_test, y_pred)

st.subheader("Model Performance")

st.write("Training R2 Score:", round(train_score * 100, 2), "%")
st.write("Testing R2 Score:", round(test_score * 100, 2), "%")
st.write("Mean Squared Error:", round(mean_squared_error(y_test, y_pred), 2))

# Step 11: Visualize predictions
st.subheader("Actual vs Predicted Quality")

fig, ax = plt.subplots()

ax.scatter(y_test, y_pred)
ax.set_xlabel("Actual Quality Rating")
ax.set_ylabel("Predicted Quality Rating")
ax.set_title("Polynomial Regression - Degree 7")

ax.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

ax.grid()
st.pyplot(fig)