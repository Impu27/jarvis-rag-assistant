"""
JARVIS - DOCUMENT INGESTION ENGINE
Pre-processes PDF documents into a ChromaDB vector store so that
JARVIS can perform fast semantic search at query time.

Pipeline:
    data/*.pdf  →  PyPDFLoader  →  Chunking  →  Embeddings  →  ChromaDB

Run this once (or whenever you add new PDFs to the data/ folder):
    python ingest_engine.py
"""

import os
import shutil

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# CONFIGURATION (must match jarvis_app.py)

DATA_PATH       = "data"        # Folder where PDFs live
CHROMA_PATH     = "chroma_db"   # Where ChromaDB will persist its index
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE      = 500           # Max characters per chunk
CHUNK_OVERLAP   = 50            # Overlap keeps context across chunk boundaries


# PIPELINE STEPS

def load_documents():
    """
    Step 1 — Load all PDFs from the data/ folder.

    DirectoryLoader walks the folder and delegates each file to PyPDFLoader,
    which extracts text page-by-page and attaches metadata (source path, page number).

    Returns:
        List[Document]: One Document per page across all PDFs.
    """
    print("📂 Loading PDFs from data/ folder…")
    loader = DirectoryLoader(DATA_PATH, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    print(f"   ✅ Loaded {len(documents)} pages from {len(set(d.metadata['source'] for d in documents))} file(s).")
    return documents


def split_documents(documents):
    """
    Step 2 — Split pages into smaller, overlapping chunks.

    Why chunk?  LLMs have a limited context window.  Smaller chunks also
    improve retrieval precision — we fetch only the paragraphs that matter.

    chunk_overlap prevents a sentence that straddles a boundary from being
    cut in half and losing meaning.

    Returns:
        List[Document]: Chunks with inherited metadata (source, page).
    """
    print(f"✂️  Splitting into chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})…")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = splitter.split_documents(documents)
    print(f"   ✅ Created {len(chunks)} chunks.")
    return chunks


def build_vector_store(chunks):
    """
    Step 3 — Embed chunks and persist them in ChromaDB.

    Each chunk is converted to a dense vector by the embedding model.
    Vectors are stored in ChromaDB so JARVIS can run fast nearest-neighbour
    searches at query time without re-embedding everything.

    The database is wiped first to avoid duplicate entries on re-runs.
    """
    # Fresh start — remove old index to avoid stale/duplicate data
    if os.path.exists(CHROMA_PATH):
        print(f"🗑️  Removing existing database at {CHROMA_PATH}/…")
        shutil.rmtree(CHROMA_PATH)

    print(f"🧠 Loading embedding model: {EMBEDDING_MODEL}…")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    print(f"💾 Embedding chunks and saving to {CHROMA_PATH}/…")
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH,
    )
    print(f"   ✅ Vector store saved ({len(chunks)} vectors).")


# ENTRY POINT

def main():
    print("=" * 55)
    print("  JARVIS — Document Ingestion Engine")
    print("=" * 55)

    # Guard: ensure the data folder exists and has content
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        print(
            f"\n📂 Created '{DATA_PATH}/' folder.\n"
            "    Drop your PDF files there and run this script again."
        )
        return

    documents = load_documents()

    if not documents:
        print(
            "\n❌ No PDFs found in data/.\n"
            "   Add at least one PDF and re-run."
        )
        return

    chunks = split_documents(documents)
    build_vector_store(chunks)

    print("\n" + "=" * 55)
    print("  🎉 Ingestion complete!")
    print("  Run:  streamlit run jarvis_app.py")
    print("=" * 55)


if __name__ == "__main__":
    main()