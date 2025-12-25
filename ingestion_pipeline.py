import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_chroma import Chroma
from dotenv import load_dotenv
import chardet

load_dotenv()

def load_documents(docs_path= "docs"):
    """Loads the documents from the given path"""

    print(f"Loading documents from {docs_path}...")

    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The path {docs_path} does not exist")
    
    loader = DirectoryLoader(
        docs_path, 
        glob="*.txt", 
        loader_cls=TextLoader,
        loader_kwargs={"autodetect_encoding": True}
    )

    documents = loader.load()

    if(len(documents) == 0):
        raise FileNotFoundError(f"No documents found in the given path {docs_path}")
    
    for i, doc in enumerate(documents[:2]):  # Show first 2 documents
        print(f"\nDocument {i+1}:")
        print(f"  Source: {doc.metadata['source']}")
        print(f"  Content length: {len(doc.page_content)} characters")
        print(f"  Content preview: {doc.page_content[:100]}...")
        print(f"  metadata: {doc.metadata}")


    return documents

def split_documents(documents, chunk_size=800, chunk_overlap=0):
    """Splits the documents into chunks"""
    print(f"Splitting documents into chunks...")

    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )

    chunks = text_splitter.split_documents(documents)
    
    if chunks:
    
        for i, chunk in enumerate(chunks[:5]):
            print(f"\n--- Chunk {i+1} ---")
            print(f"Source: {chunk.metadata['source']}")
            print(f"Length: {len(chunk.page_content)} characters")
            print(f"Content:")
            print(chunk.page_content)
            print("-" * 50)
        
        if len(chunks) > 5:
            print(f"\n... and {len(chunks) - 5} more chunks")
    
    return chunks

def create_vector_store(chunks, persist_directory="db/chroma"):
    """Creates a vector store from the chunks"""
    print(f"Creating vector store in {persist_directory}...")

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Creating Chroma vector store...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )
    print("Finished creating Chroma vector store...")

    print(f"Vector store created and persisted in {persist_directory}")
    return vector_store

def main():
    print("Starting ingestion pipeline...")

    # 1 -> Loading the files
    documents = load_documents(docs_path="docs")
    # 2 -> Chunking the files
    chunks = split_documents(documents)
    # 3 -> Embedding and storing in vector db
    vector_store = create_vector_store(chunks)



if __name__ == "__main__":
    main()