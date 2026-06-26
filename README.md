# Local OCR & RAG System

A complete system for processing Bengali and English documents locally using OCR and RAG.

## Features

- ✅ Local OCR with PaddleOCR (Bengali + English)
- ✅ GPU support for faster processing
- ✅ Vector search with FAISS
- ✅ RAG with local LLM (Ollama) or fallback
- ✅ Metadata filtering
- ✅ REST API with FastAPI
- ✅ Jupyter Notebook interface

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt


curl -fsSL https://ollama.com/install.sh | sh
ollama pull mistral
ollama serve

Open main.ipynb and run all cells

Usage
Via Jupyter Notebook
Run all cells in main.ipynb

Use the helper functions:

upload_file() - Upload documents

ask_question() - Ask questions

check_status() - Check system status

clear_system() - Clear all data

Via API
POST /upload - Upload a document

POST /query - Query the system

GET /status - Check status

DELETE /clear - Clear all data

Project Structure
text
ocr-rag-system/
├── main.ipynb              # Main Jupyter notebook
├── app/
│   ├── models.py          # Data models
│   ├── ocr_engine.py      # OCR with PaddleOCR
│   ├── vector_store.py    # FAISS vector store
│   ├── rag_system.py      # RAG system
│   └── server.py          # FastAPI server
├── uploads/               # Uploaded files
├── vector_db/             # Vector database
├── requirements.txt
└── README.md
Architecture
Document Upload: PDF or image → OCR → Text extraction

Chunking: Text → 500-word chunks with overlap

Embedding: Chunks → Vector embeddings (Sentence Transformers)

Storage: Vectors → FAISS index with metadata

Query: User query → Vector search → Context → LLM → Answer

Why This Approach
PaddleOCR: Better accuracy