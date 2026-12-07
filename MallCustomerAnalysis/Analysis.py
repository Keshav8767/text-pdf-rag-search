
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

data = pd.read_csv('Mall_Customers.csv')

st.title("Mall Customer Analysis")
st.header("Dataset")

st.dataframe(data)

X = data[['Age']]
y = data[['Annual Income']]

# First Graph
plt.figure(figsize=(8, 5))
plt.plot(X, y)
st.pyplot(plt)
plt.close()

# Second Graph
plt.figure(figsize=(8, 5))
plt.plot(X, y)
plt.xlabel("X - axis")
plt.ylabel("Y - axis")
plt.title("Plot Data")
plt.grid(True)

st.pyplot(plt)
plt.close()
