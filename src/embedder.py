import os
from typing import List
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from ingestor import load_documents, chunk_documents

CHROMA_DB_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_db")

def get_embedder() -> HuggingFaceEmbeddings:
    """
    Returns the HuggingFaceEmbeddings model, initialized and cached.
    Uses sentence-transformers/all-MiniLM-L6-v2 on CPU.
    """
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )

def build_vector_db(chunks: List[Document]) -> Chroma:
    """
    Builds the vector database from document chunks and persists it locally.
    """
    try:
        embedder = get_embedder()
        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=embedder,
            persist_directory=CHROMA_DB_DIR
        )
        vector_db.persist()
        print(f"Successfully built and persisted vector database with {len(chunks)} chunks at {CHROMA_DB_DIR}")
        return vector_db
    except Exception as e:
        print(f"Error building vector database: {e}")
        raise

def load_vector_db() -> Chroma:
    """
    Loads an existing vector database from the local persist directory.
    Checks if the DB directory exists first.
    """
    if not os.path.exists(CHROMA_DB_DIR) or not os.listdir(CHROMA_DB_DIR):
        raise FileNotFoundError(f"Chroma DB not found at {CHROMA_DB_DIR}. Please run build_vector_db first.")
    
    embedder = get_embedder()
    return Chroma(persist_directory=CHROMA_DB_DIR, embedding_function=embedder)

if __name__ == "__main__":
    test_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample_docs")
    docs = load_documents(test_path)
    docs_chunks = chunk_documents(docs)
    if docs_chunks:
        build_vector_db(docs_chunks)
