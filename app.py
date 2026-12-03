from langchain_ollama import OllamaLLM
import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant, please respond to the user question in a concise manner."),
        ("user", "Question: {question}")
    ]
)

#streamlit framework
st.title("This is my first chatbot using ollama and Gemma2:9b")
input_text = st.text_input("Enter your question:")

#Ollama model integration
llm = OllamaLLM(model="gemma2:9b")
output_parser = StrOutputParser()
chain = prompt | llm | output_parser

if input_text:
    st.write(chain.invoke({"question": input_text}))