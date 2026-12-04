import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM

DATA_FILE = "CppData.txt"
MODEL_NAME = "gemma2:2b"

st.set_page_config(page_title="C++ Q&A", page_icon="")
st.title(" C++ Q&A (Ollama + gemma2:2b)")


@st.cache_resource(show_spinner="Loading data and building vector store...")
def build_db():
    # 1. Load data
    documents = TextLoader(DATA_FILE, encoding="utf-8").load()
    # 2. Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    final_docs = splitter.split_documents(documents)
    # 3. Embed + store in FAISS
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return FAISS.from_documents(final_docs, embeddings)


@st.cache_resource
def get_llm():
    return OllamaLLM(model=MODEL_NAME)


db = build_db()
llm = get_llm()

query = st.text_input("Enter your question for C++:")

if query:
    docs = db.similarity_search(query)
    context = "\n\n".join(d.page_content for d in docs)

    prompt = f"""Answer the question using only the context below.
If the answer is not in the context, say you don't know.

Context:
{context}

Question: {query}

Answer:"""

    with st.spinner("Thinking..."):
        answer = llm.invoke(prompt)

    st.subheader("Answer")
    st.write(answer)

    with st.expander("Retrieved context"):
        for i, d in enumerate(docs, 1):
            st.markdown(f"**Chunk {i}**")
            st.write(d.page_content)