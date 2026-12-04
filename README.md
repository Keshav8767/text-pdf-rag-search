# Text/PDF RAG Search

<p align="center">
  <strong>Semantic search and retrieval for PDF and text documents using LangChain, Hugging Face embeddings, FAISS, and Ollama.</strong>
</p>

<p align="center">
  <a href="#features">Features</a> •
  <a href="#how-it-works">How It Works</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#project-structure">Project Structure</a> •
  <a href="#usage">Usage</a> •
  <a href="#configuration">Configuration</a>
</p>

## Overview

**Text/PDF RAG Search** is an experimental Retrieval-Augmented Generation (RAG) project for searching knowledge stored in plain-text and PDF documents. It demonstrates how to load documents, split them into manageable chunks, convert them into embeddings, store those embeddings in a FAISS vector index, and retrieve the most relevant sections for a question.

The repository includes:

- A text-document RAG example based on `CppData.txt`
- A PDF-document RAG example based on the included *Attention Is All You Need* paper
- A Streamlit interface powered by a local Ollama model
- A small Streamlit widget/control example

> The notebooks are the main RAG demonstrations. `app.py` currently provides a direct Ollama chatbot UI and does not yet connect its answer chain to the FAISS retriever.

## Features

- **PDF ingestion** with `PyPDFLoader`
- **Text ingestion** with `TextLoader`
- **Intelligent document chunking** using `RecursiveCharacterTextSplitter`
- **Hugging Face embeddings** through `all-MiniLM-L6-v2`
- **Fast similarity search** with `FAISS`
- **Top-k retrieval** for selecting relevant document sections
- **Local LLM inference** with Ollama and Gemma 2
- **Interactive browser UI** with Streamlit
- **Jupyter notebook examples** for learning each RAG stage step by step

## How It Works

```text
Document (PDF or TXT)
        │
        ▼
LangChain document loader
        │
        ▼
Recursive text splitting
        │
        ▼
Hugging Face embeddings
        │
        ▼
FAISS vector index
        │
        ▼
Similarity search for a user query
        │
        ▼
Top matching document chunks
        │
        ▼
Optional LLM answer generation
```

1. `PyPDFLoader` or `TextLoader` reads a source document.
2. `RecursiveCharacterTextSplitter` divides it into overlapping chunks.
3. `HuggingFaceEmbeddings` turns each chunk into a numerical vector.
4. `FAISS.from_documents(...)` creates a searchable vector index.
5. `db.similarity_search(query, k=4)` finds the chunks most similar to the question.

## Tech Stack

| Technology | Purpose |
|---|---|
| [LangChain](https://python.langchain.com/) | Document loading and RAG orchestration |
| [Hugging Face](https://huggingface.co/) | Sentence embedding model hosting |
| [Sentence Transformers](https://sbert.net/) | `all-MiniLM-L6-v2` embedding generation |
| [FAISS](https://github.com/facebookresearch/faiss) | Local vector storage and similarity search |
| [Ollama](https://ollama.com/) | Local LLM inference |
| [Gemma 2](https://ollama.com/library/gemma2) | Chat model used in `app.py` |
| [Streamlit](https://streamlit.io/) | Interactive web interface |
| Jupyter Notebook | Runnable RAG experiments |

## Quick Start

### Prerequisites

- Python 3.10 or later
- `pip` or a virtual-environment tool
- Ollama, if you want to run `app.py`
- 2 GB or more of available disk space for Python dependencies and the embedding model

### 1. Clone the Repository

```bash
git clone https://github.com/Keshav8767/text-pdf-rag-search.git
cd text-pdf-rag-search
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

```bash
# macOS/Linux
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Windows (Command Prompt)
.venv\Scripts\activate.bat
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install pypdf
```

`pypdf` is required by `PyPDFLoader` for PDF ingestion.

### 4. Install and Start Ollama

Install Ollama from the [official website](https://ollama.com/), then download the model used by the Streamlit app:

```bash
ollama pull gemma2:9b
ollama serve
```

Keep the Ollama server running while using `app.py`.

### 5. Run the Streamlit Chat App

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

### 6. Run the RAG Examples

Open either notebook in Jupyter or VS Code:

```bash
jupyter notebook
```

- `cppQ&A.ipynb` — loads `CppData.txt` and performs text retrieval
- `cppQ&A copy.ipynb` — loads `Attention is all you need.pdf` and performs PDF retrieval

## Usage

### Search the PDF

The PDF notebook follows this pattern:

```python
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

loader = PyPDFLoader("Attention is all you need.pdf")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)
chunks = text_splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

vector_store = FAISS.from_documents(chunks, embeddings)

query = "How does self-attention work?"
matching_chunks = vector_store.similarity_search(query, k=4)

for chunk in matching_chunks:
    print(chunk.page_content)
```

### Search the Text Dataset

```python
from langchain_community.document_loaders import TextLoader

loader = TextLoader("CppData.txt", encoding="utf-8")
documents = loader.load()
```

After splitting and embedding the documents, use the same FAISS search workflow as the PDF example.

### Use the Local Chat Interface

The current Streamlit app sends the user's question directly to Ollama:

```python
llm = OllamaLLM(model="gemma2:9b")
response = (prompt | llm | output_parser).invoke(
    {"question": input_text}
)
```

The app is useful as a base for turning retrieval results into a complete RAG answer:

1. Receive a question in Streamlit.
2. Retrieve relevant FAISS chunks.
3. Add those chunks to the prompt context.
4. Send the grounded prompt to Ollama.
5. Display the answer and optional sources.

## Configuration

### Chunk Size and Overlap

The PDF notebook uses:

```python
chunk_size = 500
chunk_overlap = 50
```

- Increase `chunk_size` for more context per chunk.
- Increase `chunk_overlap` to reduce context loss at chunk boundaries.
- Reduce `chunk_size` for short or highly focused documents.

### Embedding Model

The notebooks use:

```python
model_name="all-MiniLM-L6-v2"
```

This model is lightweight and suitable for local semantic search experiments. You can replace it with a different Sentence Transformers model, but the FAISS index must be rebuilt after changing the embedding model.

### Retrieval Count

The PDF notebook retrieves four chunks:

```python
docs = db.similarity_search(query, k=4)
```

Increase `k` to retrieve more context or reduce it for a smaller, more focused prompt.

### Ollama Model

`app.py` uses:

```python
OllamaLLM(model="gemma2:9b")
```

To test another installed Ollama model, change the model name:

```bash
ollama pull llama3.2
```

```python
llm = OllamaLLM(model="llama3.2")
```

## Project Structure

```text
text-pdf-rag-search/
├── app.py                       # Streamlit chatbot using a local Ollama model
├── streamlitControlls.py        # Streamlit widgets and basic UI examples
├── requirements.txt             # Python dependencies
├── CppData.txt                  # C++ knowledge/data used in one RAG notebook
├── Attention is all you need.pdf # PDF knowledge source used in another notebook
├── cppQ&A.ipynb                 # Text-loading and retrieval notebook
├── cppQ&A copy.ipynb            # PDF chunking, embedding, and FAISS notebook
└── README.md
```

## Data Sources

- **`CppData.txt`** contains C++ explanations and interview questions.
- **`Attention is all you need.pdf`** contains the Transformer paper by Vaswani et al.

The included data is intended for experimentation and learning, not for production knowledge management.

## Example Questions

### C++ Dataset

- What is polymorphism?
- Explain virtual functions.
- What is the difference between a copy constructor and an assignment operator?
- How does inheritance work in C++?

### Transformer Paper

- What problem does the Transformer solve?
- How does scaled dot-product attention work?
- Why does the model use positional encoding?
- What are the advantages of multi-head attention?

## Troubleshooting

### Ollama connection error

Make sure the Ollama server is running:

```bash
ollama serve
```

Confirm that the selected model is installed:

```bash
ollama list
ollama pull gemma2:9b
```

### Hugging Face model download problems

The embedding model is downloaded the first time the notebook runs. Check your internet connection and retry. A Hugging Face cache may also require enough disk space.

### PDF loader errors

Install the PDF backend:

```bash
python -m pip install pypdf
```

For some PDFs, extraction quality depends on whether the file contains searchable text rather than scanned images. OCR may be required for image-only PDFs.

### LangChain import compatibility

LangChain packages change frequently. If an import fails, compare the installed package versions and upgrade all LangChain dependencies together:

```bash
python -m pip install --upgrade langchain langchain-community langchain-huggingface langchain-ollama langchain-text-splitters
```

## Possible Improvements

- Add a complete Streamlit RAG interface for PDF uploads
- Add source-page or source-line citations in generated answers
- Persist the FAISS index instead of rebuilding it every run
- Support configurable chunk sizes and retrieval counts in the UI
- Stream LLM responses
- Add OCR support for scanned PDFs
- Add a re-ranking stage
- Add chat history and conversational retrieval
- Add evaluation for retrieval relevance
- Add tests and a sample automated pipeline

## Contributing

Contributions are welcome:

1. Fork the repository.
2. Create a feature branch.
3. Make your changes.
4. Run the application or relevant notebook.
5. Open a pull request with a clear summary.

## Author

Created by [Keshav8767](https://github.com/Keshav8767).

## Repository

- [GitHub Repository](https://github.com/Keshav8767/text-pdf-rag-search)
