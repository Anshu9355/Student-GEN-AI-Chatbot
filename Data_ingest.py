
from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Project directory
BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "Documents"


# Load documents
def load_documents():

    documents = []

    if not DOCUMENTS_DIR.exists():
        raise FileNotFoundError("Documents folder not found!")

    for file_path in DOCUMENTS_DIR.glob("*.txt"):

        print(f"Loading: {file_path.name}")

        loader = TextLoader(
            str(file_path),
            encoding="utf-8"
        )

        loaded_docs = loader.load()
        documents.extend(loaded_docs)

    if not documents:
        raise ValueError("No TXT documents found!")

    print(f"\nTotal documents loaded: {len(documents)}")

    return documents


# Split documents into chunks
def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Total chunks created: {len(chunks)}")

    return chunks


# Test document ingestion
if __name__ == "__main__":

    try:
        print("Starting document ingestion...\n")

        documents = load_documents()

        chunks = split_documents(documents)

        print("\nDocument ingestion successful!")

        print("\nFirst chunk preview:")
        print(chunks[0].page_content)

        print("\nChunk metadata:")
        print(chunks[0].metadata)

    except Exception as e:
        print("\nDocument ingestion failed!")
        print("Error:", e)
