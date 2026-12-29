
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

CHROMA_DB_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "student_policy"


def get_api_key():
    try:
        key = st.secrets.get("GOOGLE_API_KEY")
        if key:
            return key
    except Exception:
        pass

    return os.getenv("GOOGLE_API_KEY")


def get_embeddings():
    api_key = get_api_key()

    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing!")

    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )


def create_vector_store(chunks):
    if not chunks:
        raise ValueError("No document chunks received!")

    CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DB_DIR)
    )

    ids = [f"chunk_{i}" for i in range(len(chunks))]

    vector_store.add_documents(
        documents=chunks,
        ids=ids
    )

    print(f"Stored {len(chunks)} chunks in ChromaDB!")
    return vector_store


def get_vector_store():
    from Data_ingest import load_documents, split_documents

    database_file = CHROMA_DB_DIR / "chroma.sqlite3"

    if not database_file.exists():
        print("ChromaDB not found. Creating database...")

        documents = load_documents()
        chunks = split_documents(documents)

        return create_vector_store(chunks)

    print("Existing ChromaDB found. Connecting...")

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DB_DIR)
    )


if __name__ == "__main__":
    try:
        from Data_ingest import load_documents, split_documents

        documents = load_documents()
        chunks = split_documents(documents)

        vector_store = create_vector_store(chunks)

        results = vector_store.similarity_search(
            "What is mentioned in the student policy?",
            k=2
        )

        for result in results:
            print(result.page_content)

        print("\nChromaDB integration successful!")

    except Exception as e:
        print("ChromaDB integration failed!")
        print("Error:", e)
