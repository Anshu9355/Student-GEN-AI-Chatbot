
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma


# Project configuration
BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env", override=True)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

CHROMA_DB_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "student_policy"


# Create Gemini embedding model
def get_embeddings():

    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is missing!")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=GOOGLE_API_KEY
    )

    return embeddings


# Create and store vectors in ChromaDB
def create_vector_store(chunks):

    if not chunks:
        raise ValueError("No document chunks received!")

    embeddings = get_embeddings()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DB_DIR)
    )

    # Stable IDs prevent duplicate chunks on repeated ingestion
    ids = [
        f"chunk_{i}"
        for i in range(len(chunks))
    ]

    vector_store.add_documents(
        documents=chunks,
        ids=ids
    )

    print(f"\nStored {len(chunks)} chunks in ChromaDB!")

    return vector_store


# Load existing vector database
def get_vector_store():

    embeddings = get_embeddings()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DB_DIR)
    )

    return vector_store


# Test database integration
if __name__ == "__main__":

    try:
        from Data_ingest import load_documents, split_documents

        print("Starting ChromaDB integration...\n")

        documents = load_documents()

        chunks = split_documents(documents)

        vector_store = create_vector_store(chunks)

        print("\nTesting similarity search...")

        results = vector_store.similarity_search(
            "What is mentioned in the student policy?",
            k=2
        )

        print("\nRetrieved Documents:")

        for i, doc in enumerate(results, start=1):

            print(f"\nResult {i}:")
            print(doc.page_content)
            print("Metadata:", doc.metadata)

        print("\nChromaDB integration successful!")

    except Exception as e:

        print("\nChromaDB integration failed!")
        print("Error:", e)
