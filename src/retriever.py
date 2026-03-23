import os
from langchain_core.vectorstores import VectorStoreRetriever
from embedder import load_vector_db

def get_retriever(k: int = 4) -> VectorStoreRetriever:
    """
    Loads the vector DB and returns a retriever configured for similarity search.
    """
    try:
        vector_db = load_vector_db()
        return vector_db.as_retriever(search_type="similarity", search_kwargs={"k": k})
    except Exception as e:
        print(f"Error initializing retriever: {e}")
        raise

def retrieve_context(query: str) -> str:
    """
    Uses the retriever to find relevant chunks for the query and joins them.
    """
    try:
        retriever = get_retriever()
        docs = retriever.invoke(query)
        context = "\n\n---\n\n".join([doc.page_content for doc in docs])
        return context
    except Exception as e:
        print(f"Error retrieving context for query '{query}': {e}")
        return ""
