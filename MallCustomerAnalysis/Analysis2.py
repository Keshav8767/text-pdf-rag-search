
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# Step 1: Load Dataset
data = pd.read_csv('Mall_Customers.csv')

st.title("Mall Customer Analysis")

# Step 2: Display Dataset
st.header("Dataset")
st.dataframe(data)

# Step 3: Pandas Operations
st.header("Pandas Operations")

st.write("First 5 Records:")
st.dataframe(data.head())

st.write("Dataset Shape:", data.shape)

st.write("Statistical Summary:")
st.dataframe(data.describe())

st.write("Missing Values:")
st.write(data.isnull().sum())

# Filter customers whose age is greater than 30
st.write("Customers Above Age 30:")
st.dataframe(data[data['Age'] > 30])

# Step 4: NumPy Operations
st.header("NumPy Operations")

age = data['Age'].to_numpy()
income = data['Annual Income'].to_numpy()

st.write("Maximum Age:", np.max(age))
st.write("Minimum Age:", np.min(age))
st.write("Average Age:", np.mean(age))

st.write("Maximum Income:", np.max(income))
st.write("Minimum Income:", np.min(income))
st.write("Average Income:", np.mean(income))

# Step 5: Data Visualization
st.header("Data Visualization")

X = data[['Age']]
y = data[['Annual Income']]

# Scatter Plot
plt.figure(figsize=(8, 5))
plt.scatter(X, y)
plt.xlabel("Age")
plt.ylabel("Annual Income")
plt.title("Age vs Annual Income")
plt.grid(True)
st.pyplot(plt)
plt.close()

# Histogram
plt.figure(figsize=(8, 5))
plt.hist(age, bins=10)
plt.xlabel("Age")
plt.ylabel("Number of Customers")
plt.title("Age Distribution")
plt.grid(True)
st.pyplot(plt)
plt.close()