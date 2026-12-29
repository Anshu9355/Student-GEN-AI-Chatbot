
from db_manager import get_vector_store
from lang_chain import build_rag_chain


# Initialize RAG system
def initialize_rag():

    print("Initializing RAG system...")

    vector_store = get_vector_store()

    rag_chain = build_rag_chain(vector_store)

    print("RAG system initialized successfully!")

    return rag_chain


# Ask question
def ask_question(rag_chain, question):

    if not question.strip():
        raise ValueError("Question cannot be empty!")

    response = rag_chain.invoke(
        {"question": question}
    )

    answer = response["answer"]

    source_documents = response["context"]

    sources = [
        {
            "source": doc.metadata.get("source", "Unknown"),
            "content": doc.page_content
        }
        for doc in source_documents
    ]

    return {
        "answer": answer,
        "sources": sources
    }


# Test RAG system
if __name__ == "__main__":

    try:

        rag_chain = initialize_rag()

        print("\nStudent Policy Chatbot is ready!")

        while True:

            question = input(
                "\nAsk your question (type 'exit' to stop): "
            )

            if question.lower().strip() == "exit":
                print("Goodbye!")
                break

            result = ask_question(
                rag_chain,
                question
            )

            print("\nAI Answer:")
            print(result["answer"])

            print("\nRetrieved Sources:")

            for source in result["sources"]:
                print(source["source"])

    except Exception as e:

        print("\nRAG initialization failed!")
        print("Error:", e)
