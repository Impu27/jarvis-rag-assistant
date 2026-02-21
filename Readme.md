# 🤖 JARVIS — RAG-Powered AI Assistant

> **Just A Rather Very Intelligent System**  
> Ask questions about your own PDF documents. JARVIS answers using only what's in your files — no hallucinations, full source citations.

Built with **LangChain · ChromaDB · Ollama · Streamlit**.

---

## Architecture

```
Your PDFs
   ↓
ingest_engine.py
   ├── PyPDFLoader     → extract text page-by-page
   ├── RecursiveTextSplitter → break into 500-char overlapping chunks
   ├── MiniLM-L6-v2   → embed each chunk into a vector
   └── ChromaDB        → persist vectors to disk

jarvis_app.py  (at query time)
   ├── MiniLM-L6-v2   → embed the user's question
   ├── ChromaDB        → similarity search → top-K chunks
   ├── ChatPromptTemplate → inject chunks as context
   └── Ollama (llama3.2:1b) → generate a grounded answer
```

---

## Quick Start

### 1 — Prerequisites
```bash
# Install Ollama (runs LLM locally — no API key needed)
# https://ollama.ai
ollama pull llama3.2:3b
```

### 2 — Install Python dependencies
```bash
pip install -r requirements.txt

# macOS only (needed for voice input):
brew install portaudio
```

### 3 — Add your PDFs
```bash
mkdir data
cp your-document.pdf data/
```

### 4 — Index the documents
```bash
python ingest_engine.py
```

### 5 — Launch JARVIS
```bash
streamlit run jarvis_app.py
```

---

## Features

| Feature | Detail |
|---|---|
| 📄 PDF ingestion | Bulk-index any number of PDFs via `ingest_engine.py` |
| ➕ Live upload | Add PDFs mid-session from the sidebar |
| 🔍 Semantic search | Similarity-score-threshold retrieval (no irrelevant chunks) |
| 🗣️ Voice input | Speak your question — transcribed via Google Speech API |
| 📚 Source citations | Every answer links back to document name and page number |
| 💬 Chat history | Full conversation kept in session state |
| 📊 Live metrics | Chunks indexed · questions asked · model name |

---

## Project Structure

```
jarvis/
├── jarvis_app.py       ← Streamlit UI + RAG query engine
├── ingest_engine.py    ← One-time PDF → ChromaDB pipeline
├── requirements.txt    ← Pinned dependencies
├── data/               ← Drop your PDFs here  (git-ignored)
└── chroma_db/          ← Auto-generated vector store (git-ignored)
```

---

## Tech Stack

- **[LangChain](https://langchain.com)** — RAG chain orchestration
- **[ChromaDB](https://www.trychroma.com)** — local vector database
- **[Ollama](https://ollama.ai)** — run LLMs locally (no GPU required for 1B model)
- **[sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)** — fast, lightweight embeddings
- **[Streamlit](https://streamlit.io)** — interactive web UI

---

## .gitignore

```
chroma_db/
data/
__pycache__/
*.pyc
.env
```
