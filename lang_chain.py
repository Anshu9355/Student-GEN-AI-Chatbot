
from langchain_core.runnables import (
    RunnableLambda,
    RunnablePassthrough
)
from langchain_core.output_parsers import StrOutputParser

from llm_provider import get_llm
from prompt import get_rag_prompt


# Format retrieved documents
def format_documents(documents):

    formatted_context = []

    for doc in documents:

        source = doc.metadata.get("source", "Unknown")

        content = doc.page_content

        formatted_context.append(
            f"Source: {source}\nContent: {content}"
        )

    return "\n\n".join(formatted_context)


# Build RAG chain
def build_rag_chain(vector_store):

    llm = get_llm()

    prompt = get_rag_prompt()

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )

    # Retrieve relevant documents
    retrieve_documents = RunnableLambda(
        lambda inputs: retriever.invoke(
            inputs["question"]
        )
    )

    # Build complete RAG workflow
    rag_chain = (
        RunnablePassthrough.assign(
            context=retrieve_documents
        )
        .assign(
            answer=(
                RunnableLambda(
                    lambda inputs: {
                        "context": format_documents(
                            inputs["context"]
                        ),
                        "question": inputs["question"]
                    }
                )
                | prompt
                | llm
                | StrOutputParser()
            )
        )
    )

    return rag_chain
