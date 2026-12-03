import streamlit as st
import pandas as pd

st.title("Hello, Streamlit!")
st.write("This is a simple Streamlit app.")

#conditional logic with widgets

name = st.text_input("Enter your name:")
if st.button("Submit"):
    st.write(f"Hello, {name}!")


# file uploader widget
upload_file = st.file_uploader("Upload a CSV file", type='csv')
if upload_file:
    df = pd.read_csv(upload_file)
    st.write("Here is the data from the uploaded CSV file:")
    st.dataframe(df)

    st.header("this is a header")
    st.subheader("this is a subheader")
    st.markdown("This is a markdown text. You can use **bold**, *italic*, and other formatting options.")
    st.code("print('Hello, Streamlit!')", language='python')


st.text_input('What is your name?')
st.text_area('Tell us about yourself')
st.number_input('Enter a number', min_value=0, max_value=100, value=50)
st.slider('Select a range of values', 0, 100, (25, 75))
st.selectbox('Choose an option', ['Option 1', 'Option 2', 'Option 3'])
st.multiselect('Select multiple options', ['Option A', 'Option B', 'Option C'])
st.radio('Choose one', ['Choice 1', 'Choice 2', 'Choice 3'])
st.checkbox('Check this box')

option = st.radio('Select an option:', ['Option 1', 'Option 2', 'Option 3'])
if option == 'Option 1':
    st.write('You selected Option 1')
else :
    st.write('You selected Option 2 or Option 3')


with st.form("my_form"):
    st.write("Inside the form")
    name = st.text_input("Enter your name:")
    age = st.number_input("Enter your age:", min_value=0, max_value=120)
    submitted = st.form_submit_button("Submit")
    if submitted:
        st.write(f"Hello, {name}! You are {age} years old.")