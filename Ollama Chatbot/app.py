import streamlit as st
import os
from dotenv import load_dotenv

from langchain_ollama import OllamaLLM
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# Load env variables
load_dotenv()

# ❌ Disable LangSmith (prevents 403 error)
os.environ["LANGCHAIN_TRACING_V2"] = "false"

# ✅ Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond to user queries."),
        ("user", "Question: {question}")
    ]
)

# ✅ Response function
def generate_response(question, model_name, temperature, max_tokens):
    llm = OllamaLLM(
        model=model_name,
        temperature=temperature
    )
    
    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser
    
    answer = chain.invoke({"question": question})
    return answer

# ✅ Streamlit UI
st.title("🧠 Q&A Chatbot with Ollama")

# Sidebar
llm = st.sidebar.selectbox("Select Model", ["mistral", "llama3"])
temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.7)
max_tokens = st.sidebar.slider("Max Tokens", 50, 300, 150)

# Input
st.write("Ask anything 👇")
user_input = st.text_input("You:")

# Output
if user_input:
    response = generate_response(user_input, llm, temperature, max_tokens)
    st.write(response)
else:
    st.write("Please enter a question.")