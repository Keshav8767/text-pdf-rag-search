
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

#Step 1: Load the dataset
st.title("Polynomial Regression App - ice Cream Sales Prediction")
st.header("Step 1: Load and Display the Dataset")
uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

#Loading and Displaying the Data
if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.dataframe(data)

    #Step 2: Visualize the Data
    st.header("Step 2: Visualize Temperature vs Ice Cream Sales")

    X = data[['Temperature_C']]
    y = data['Ice_Cream_Units_Sold']

    fig, ax = plt.subplots()
    ax.scatter(data['Temperature_C'], data['Ice_Cream_Units_Sold'], color='blue')
    ax.set_xlabel('Temperature')
    ax.set_ylabel('Ice Cream Sales')
    ax.set_title("Scatter Plot")
    st.pyplot(fig)

    #Step 3: Train the Polynomial Regression Model
    st.header("Step 3: Train the Polynomial Regression Model")

    # Step 4: Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Step 5: Train the model
    poly = PolynomialFeatures(degree=2)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    regressor = LinearRegression()
    regressor.fit(X_train_poly, y_train)

    st.success("Model trained successfully!")

    #Step 6: visualize the regression line
    st.header("Step 4: Visualize the Regression Line")

    X_plot = pd.DataFrame({
        'Temperature_C': sorted(X['Temperature_C'])
    })

    X_plot_poly = poly.transform(X_plot)

    fig2, ax2 = plt.subplots()
    ax2.scatter(X_train, y_train, color='blue', label='Training Data')
    ax2.plot(X_plot, regressor.predict(X_plot_poly), color='red', label='Regression Line')
    ax2.set_xlabel('Temperature')
    ax2.set_ylabel('Ice Cream Sales')
    ax2.set_title("Polynomial Regression")
    ax2.legend()
    st.pyplot(fig2)

    
    #Step 7: Make Predictions
    st.header("Step 5: Make Prediction")

    temperature = st.number_input("Enter Temperature (°C)", value=25.0)

    if st.button("Predict Ice Cream Sales"):
        input_data = pd.DataFrame({
            'Temperature_C': [temperature]
        })

        input_poly = poly.transform(input_data)

        prediction = regressor.predict(input_poly)

        st.success(f"Predicted Ice Cream Sales: {prediction[0]:.2f} Units")
else:
    st.info("Please upload a CSV file.")

