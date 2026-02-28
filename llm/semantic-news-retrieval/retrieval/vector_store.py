"""
Vector store management using ChromaDB.
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from retrieval.embeddings import EmbeddingGenerator
from config.settings import Settings


class VectorStore:
    """Manages vector storage and retrieval using ChromaDB."""

    def __init__(self, settings: Settings):
        """Initialize the vector store."""
        self.settings = settings
        self.embedding_generator = EmbeddingGenerator(settings)

        # Get text splitter configuration
        doc_loading = settings.get_config_section("document_loading")
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            add_start_index=True,
            separators=["\n\n", "\n", " ", ""],
        )

        # Ensure vector DB directory exists
        Path(settings.vector_db_path).mkdir(parents=True, exist_ok=True)

    def create_from_documents(self, documents: List[Document]) -> None:
        """Create vector store from documents."""
        if self.settings.debug:
            print(f"Creating vector store from {len(documents)} documents...")

        # Split documents into chunks
        chunks = self.text_splitter.split_documents(documents)

        if self.settings.debug:
            print(f"Split into {len(chunks)} chunks")

        # Create vector store with cosine similarity
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embedding_generator,
            persist_directory=self.settings.vector_db_path,
            collection_name=self.settings.chroma_collection_name,
            collection_metadata={"hnsw:space": "cosine"},
        )

        if self.settings.debug:
            print(
                f"Vector store created and persisted to {self.settings.vector_db_path}"
            )

    def load_existing(self) -> None:
        """Load existing vector store from disk."""
        if not os.path.exists(self.settings.vector_db_path):
            raise FileNotFoundError(
                f"Vector store not found at {self.settings.vector_db_path}"
            )

        self.vectorstore = Chroma(
            persist_directory=self.settings.vector_db_path,
            embedding_function=self.embedding_generator,
            collection_name=self.settings.chroma_collection_name,
            collection_metadata={"hnsw:space": "l2"},
        )
        """
        other similarity options
        "hnsw:space": "cosine" - Cosine similarity (0 to 1, higher = more similar)
        "hnsw:space": "l2" - L2/Euclidean distance (0 to ∞, lower = more similar)
        "hnsw:space": "ip" - Inner product (can be negative, higher = more similar)
        """

        if self.settings.debug:
            print(f"Loaded existing vector store from {self.settings.vector_db_path}")

    def similarity_search(self, query: str, k: Optional[int] = None) -> List[Document]:
        """Perform similarity search."""
        if not self.vectorstore:
            raise ValueError("Vector store not initialized")

        k = k or self.settings.retrieval_k

        if self.settings.debug:
            print(f"Performing similarity search for: {query[:50]}...")

        return self.vectorstore.similarity_search(query, k=k)

    def similarity_search_with_score(
        self, query: str, k: Optional[int] = None
    ) -> List[tuple]:
        """Perform similarity search with scores."""
        if not self.vectorstore:
            raise ValueError("Vector store not initialized")

        k = k or self.settings.retrieval_k

        if self.settings.debug:
            print(f"Performing similarity search with scores for: {query[:50]}...")

        return self.vectorstore.similarity_search_with_score(query, k=k)

    def get_retriever(self, search_type: str = "similarity", k: Optional[int] = None):
        """Get a retriever for the vector store."""
        if not self.vectorstore:
            raise ValueError("Vector store not initialized")

        k = k or self.settings.retrieval_k

        return self.vectorstore.as_retriever(
            search_type=search_type, search_kwargs={"k": k}
        )

    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the vector store collection."""
        if not self.vectorstore:
            raise ValueError("Vector store not initialized")

        collection = self.vectorstore._collection
        count = collection.count()

        return {
            "collection_name": self.settings.chroma_collection_name,
            "document_count": count,
            "persist_directory": self.settings.vector_db_path,
        }
