"""
JARVIS - AI ASSISTANT WITH RAG ARCHITECTURE

A Retrieval-Augmented Generation (RAG) system that combines document knowledge
with LLM intelligence to provide accurate, source-backed answers.

RAG Pipeline:
1. RETRIEVAL   → Search ChromaDB for relevant document chunks
2. AUGMENTATION → Inject retrieved chunks into the LLM prompt as context
3. GENERATION  → Ollama LLM produces an answer grounded in your documents

Author: github.com/yourhandle
"""

import os
import tempfile
from pathlib import Path
from typing import List

import streamlit as st
import speech_recognition as sr

# LangChain imports
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# CONFIGURATION

CHROMA_PATH     = "chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL = "llama3.2:3b"
LLM_TEMPERATURE = 0.3
CHUNK_SIZE      = 500
CHUNK_OVERLAP   = 50
TOP_K_RESULTS   = 3


# PAGE CONFIG & STYLING

st.set_page_config(
    page_title="JARVIS AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.main { background-color: #0E1117; }

.stButton>button {
    background-color: #1E88E5;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 0.5rem 2rem;
    font-weight: 600;
    transition: all 0.3s;
}
.stButton>button:hover {
    background-color: #1565C0;
    box-shadow: 0 0 20px #1E88E5;
}
.stTextInput>div>div>input {
    background-color: #1E1E1E;
    color: #E0E0E0;
    border: 1px solid #1E88E5;
    border-radius: 8px;
}
.jarvis-title {
    font-size: 3rem;
    font-weight: bold;
    color: #1E88E5;
    text-align: center;
    text-shadow: 0 0 20px #1E88E5;
    margin-bottom: 0.25rem;
}
.jarvis-subtitle {
    text-align: center;
    color: #B0BEC5;
    font-size: 1.1rem;
    margin-bottom: 2rem;
}
</style>
""", unsafe_allow_html=True)


# CACHED RESOURCE INITIALIZATION

@st.cache_resource
def initialize_embeddings() -> HuggingFaceEmbeddings:
    """Load embedding model once and reuse across sessions."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@st.cache_resource
def initialize_vector_store(_embeddings) -> Chroma | None:
    """
    Load the persistent ChromaDB vector store from disk.
    Returns None if no database has been created yet.
    The leading underscore tells Streamlit not to hash this argument.
    """
    if not os.path.exists(CHROMA_PATH):
        return None
    return Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=_embeddings,
    )


@st.cache_resource
def initialize_llm() -> OllamaLLM:
    """Connect to local Ollama instance once and reuse."""
    return OllamaLLM(model=OLLAMA_MODEL, temperature=LLM_TEMPERATURE)


# DOCUMENT PROCESSING

def process_uploaded_file(uploaded_file) -> List:
    """
    Save an uploaded PDF to a temp file, parse it, and split into chunks.

    Steps:
        1. Write the upload buffer to a temporary .pdf file.
        2. Use PyPDFLoader to extract text page-by-page.
        3. Split text into overlapping chunks for better retrieval coverage.

    Returns:
        List[Document]: Chunks ready to be embedded and stored.
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    try:
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
        )
        return splitter.split_documents(documents)
    finally:
        os.unlink(tmp_path)  # Always clean up the temp file


def add_to_vector_store(chunks: List, vector_store, embeddings) -> Chroma:
    """
    Embed document chunks and persist them in ChromaDB.

    If no database exists yet, create one from scratch.
    Otherwise append new chunks to the existing store.

    Returns:
        Chroma: Updated vector store instance.
    """
    if vector_store is None:
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=CHROMA_PATH,
        )
    else:
        vector_store.add_documents(chunks)
        # Sync session state so the sidebar metrics update immediately
        st.session_state.vector_store = vector_store

    return vector_store


# RAG QUERY ENGINE

def query_rag_system(question: str, vector_store: Chroma, llm: OllamaLLM):
    """
    Run the full RAG pipeline for a user question.

    Pipeline:
        1. RETRIEVAL   — ChromaDB similarity search returns top-K chunks.
        2. AUGMENTATION — Chunks are stuffed into a system prompt as context.
        3. GENERATION  — Ollama LLM reads the context and writes an answer.

    Args:
        question:     The user's natural-language question.
        vector_store: Populated ChromaDB instance.
        llm:          Ollama language model.

    Returns:
        Tuple[str, List[Document]]: (answer text, source documents)
    """
    # Step 1 — Retrieval: find the most semantically similar chunks
    retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": TOP_K_RESULTS},
    )

    # Step 2 — Augmentation: define the prompt that wraps the context
    system_prompt = (
    "You are JARVIS, a helpful AI assistant. "
    "The following excerpts are from a document the user has uploaded. "
    "Read them carefully and answer the question based on what you find. "
    "Always try to give a detailed answer using the excerpts. "
    "Only say you don't know if the excerpts contain absolutely no relevant information.\n\n"
    "Document excerpts:\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # Step 3 — Generation: chain retriever → prompt → LLM
    qa_chain  = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, qa_chain)

    response = rag_chain.invoke({"input": question})
    return response["answer"], response["context"]


# VOICE INPUT

def listen_to_voice() -> str:
    """
    Capture a spoken question via the microphone and transcribe it.

    Uses Google's free Speech Recognition API (requires internet).
    Swap `recognize_google` with `recognize_whisper` for a fully offline setup.

    Returns:
        str: Transcribed text, or empty string on failure.
    """
    recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            st.info("🎤 Listening… speak now!")
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = recognizer.listen(source, timeout=5)

        st.info("🔄 Transcribing…")
        return recognizer.recognize_google(audio)

    except sr.WaitTimeoutError:
        st.error("⏱️ Timeout — please try again.")
    except sr.UnknownValueError:
        st.error("❌ Could not understand audio. Speak clearly and try again.")
    except Exception as e:
        st.error(f"❌ Microphone error: {e}")

    return ""


# MAIN APPLICATION

def main():
    """
    Entry point for the Streamlit app.

    Layout
    ------
    Sidebar : PDF upload · voice input · system status · architecture overview
    Main    : Metrics row · chat history · chat input
    """

    # Header
    st.markdown('<p class="jarvis-title">🤖 JARVIS</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="jarvis-subtitle">Just A Rather Very Intelligent System</p>',
        unsafe_allow_html=True,
    )

    # Resource initialisation
    embeddings = initialize_embeddings()
    llm        = initialize_llm()

    if "vector_store" not in st.session_state:
        st.session_state.vector_store = initialize_vector_store(embeddings)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Metrics row
    chunks_indexed  = (
        st.session_state.vector_store._collection.count()
        if st.session_state.vector_store
        else 0
    )
    questions_asked = sum(
        1 for m in st.session_state.chat_history if m["role"] == "user"
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("📄 Chunks Indexed", chunks_indexed)
    col2.metric("🧠 LLM Model",      OLLAMA_MODEL)
    col3.metric("💬 Questions Asked", questions_asked)

    st.divider()

    # Sidebar
    with st.sidebar:

        # PDF Upload
        st.header("📁 Knowledge Base")
        uploaded_file = st.file_uploader(
            "Upload PDF Document",
            type=["pdf"],
            help="Add a PDF to JARVIS's knowledge base",
        )

        if uploaded_file:
            with st.spinner("📚 Processing document…"):
                try:
                    chunks = process_uploaded_file(uploaded_file)
                    st.session_state.vector_store = add_to_vector_store(
                        chunks, st.session_state.vector_store, embeddings
                    )
                    st.success(f"✅ Added {len(chunks)} chunks from **{uploaded_file.name}**")
                    st.rerun()   # Refresh metrics row
                except Exception as e:
                    st.error(f"❌ Error processing file: {e}")

        st.divider()

        # Voice Input
        st.header("🎙️ Voice Input")
        if st.button("🎤 Listen", use_container_width=True):
            voice_text = listen_to_voice()
            if voice_text:
                st.session_state.voice_query = voice_text
                st.success(f"Heard: *{voice_text}*")

        st.divider()

        # System Status
        st.header("⚙️ System Status")
        if st.session_state.vector_store:
            st.success("✅ Vector database loaded")
        else:
            st.warning(
                "⚠️ No database found.\n\n"
                "Run `python ingest_engine.py` first, or upload a PDF above."
            )
        st.info(f"🧠 Ollama model: `{OLLAMA_MODEL}`")

        st.divider()

        # Architecture Overview — helps reviewers understand the system at a glance
        st.header("🏗️ How It Works")
        st.markdown("""
```
   Question
      ↓
 Embedding Model
 (MiniLM-L6-v2)
      ↓
 ChromaDB Search  ← Your PDFs
      ↓
 Top-K Chunks
      ↓
 Ollama LLM
 (llama3.2:1b)
      ↓
 Answer + Sources
```
        """)

    # Chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if "sources" in message:
                with st.expander("📚 View Sources"):
                    for i, src in enumerate(message["sources"], 1):
                        st.markdown(f"**Source {i}:** {src}")

    # Chat input (also accepts voice query injected from sidebar)
    query = st.chat_input("Ask JARVIS anything about your documents…")

    if "voice_query" in st.session_state:
        query = st.session_state.pop("voice_query")

    # Query processing
    if query:
        st.session_state.chat_history.append({"role": "user", "content": query})

        with st.chat_message("user"):
            st.write(query)

        if st.session_state.vector_store is None:
            with st.chat_message("assistant"):
                msg = (
                    "⚠️ No knowledge base found!\n\n"
                    "Please either:\n"
                    "1. Run `python ingest_engine.py` to index documents in `data/`\n"
                    "2. Upload a PDF via the sidebar"
                )
                st.error(msg)
                st.session_state.chat_history.append({"role": "assistant", "content": msg})
        else:
            with st.chat_message("assistant"):
                with st.spinner("🤔 Thinking…"):
                    try:
                        answer, sources = query_rag_system(
                            query, st.session_state.vector_store, llm
                        )

                        st.write(answer)

                        source_list = []
                        if sources:
                            st.markdown("---")
                            st.markdown("**📚 Sources:**")
                            for i, doc in enumerate(sources, 1):
                                name = Path(doc.metadata.get("source", "Unknown")).name
                                page = doc.metadata.get("page", "N/A")
                                info = f"{name} — page {page}"
                                st.markdown(f"{i}. {info}")
                                source_list.append(info)

                        history_entry = {"role": "assistant", "content": answer}
                        if source_list:
                            history_entry["sources"] = source_list
                        st.session_state.chat_history.append(history_entry)

                    except Exception as e:
                        msg = f"❌ Error: {e}"
                        st.error(msg)
                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": msg}
                        )


if __name__ == "__main__":
    main()