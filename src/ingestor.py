import os
from typing import List
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def load_documents(data_path: str) -> List[Document]:
    """
    Loads all .txt and .pdf files from the specified directory.
    Uses DirectoryLoader with glob patterns.
    """
    documents = []
    
    # Load TXT files
    try:
        txt_loader = DirectoryLoader(data_path, glob="**/*.txt", loader_cls=TextLoader)
        txt_docs = txt_loader.load()
        documents.extend(txt_docs)
        print(f"Loaded {len(txt_docs)} TXT documents.")
    except Exception as e:
        print(f"Error loading TXT files: {e}")

    # Load PDF files
    try:
        pdf_loader = DirectoryLoader(data_path, glob="**/*.pdf", loader_cls=PyPDFLoader)
        pdf_docs = pdf_loader.load()
        documents.extend(pdf_docs)
        print(f"Loaded {len(pdf_docs)} PDF documents.")
    except Exception as e:
        print(f"Error loading PDF files: {e}")

    print(f"Total documents loaded: {len(documents)}")
    return documents

def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    Splits documents into smaller chunks for vector embedding using RecursiveCharacterTextSplitter.
    Limits chunk_size to 500 and chunk_overlap to 50.
    """
    try:
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(documents)
        print(f"Created {len(chunks)} chunks from {len(documents)} documents.")
        return chunks
    except Exception as e:
        print(f"Error chunking documents: {e}")
        return []

if __name__ == "__main__":
    test_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample_docs")
    docs = load_documents(test_path)
    if docs:
        chunks = chunk_documents(docs)
        if chunks:
            print(f"Sample chunk: {chunks[0].page_content[:100]}...")
