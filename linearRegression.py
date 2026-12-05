import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

#Step 1: Load the dataset
st.title("Simple Linear Regression App - Salary Prediction")
st.header("Step 1: Load and Display the Dataset")
uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

#Data Loading and Display
if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.dataframe(data)

# Step 2: Visualize the Data
st.header("Step 2: Visualize Salary vs Years of Experience")
fig, ax = plt.subplots()
ax.scatter(data['YearsExperience'], data['Salary'], color='blue')
ax.set_xlabel('Years of Experience')
ax.set_ylabel('Salary')
ax.set_title("Scatter Plot")
st.pyplot(fig)

# Step 3: Train the Linear Regression Model
st.header("Step 3: Train the Linear Regression Model")
X = data[['YearsExperience']]
y = data['Salary']

# Step 4: Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Train the model
regressor = LinearRegression()
regressor.fit(X_train, y_train)
st.success("Model trained successfully!")

#Step 6: visualize the regression line
st.header("Step 4: Visualize the Regression Line")
fig2, ax2 = plt.subplots()
ax2.scatter(X_train, y_train, color='blue', label='Training Data')
ax2.plot(X_train, regressor.predict(X_train), color='red', label='Regression Line')
ax2.set_xlabel('Years of Experience')
ax2.set_ylabel('Salary')
ax2.set_title("Linear Regression")
ax2.legend()
st.pyplot(fig2)

#Step 7: Make Predictions
st.header("Step 5: Make Predictions")
experience = st.number_input("Enter Years of Experience to Predict Salary:", min_value=0.0, step=0.1)
if st.button("Predict Salary"):
    prediction = regressor.predict([[experience]])
    st.success(f"Predicted Salary: Rs{prediction[0]:,.2f}")