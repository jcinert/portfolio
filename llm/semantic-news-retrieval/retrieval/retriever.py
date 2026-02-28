"""
Main retrieval orchestrator for the news retrieval system.
"""

import pandas as pd
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from retrieval.vector_store import VectorStore
from retrieval.embeddings import EmbeddingGenerator
from config.settings import Settings


class NewsRetriever:
    """Main class orchestrating the news retrieval process."""

    def __init__(self, settings: Settings):
        """Initialize the news retriever."""
        self.settings = settings
        self.vector_store = VectorStore(settings)
        self.embedding_generator = EmbeddingGenerator(settings)
        self.documents: List[Document] = []

    def preprocess_data(self) -> List[Document]:
        """Preprocess news data from parquet file."""
        if self.settings.debug:
            print("Starting data preprocessing...")

        # Load parquet data
        data_file = self.settings.get_data_file_path()
        if not Path(data_file).exists():
            raise FileNotFoundError(f"Data file not found: {data_file}")

        df = pd.read_parquet(data_file)

        # Add unique ID for each row if not already present
        if "unique_id" not in df.columns:
            df["unique_id"] = [str(uuid.uuid4()) for _ in range(len(df))]
            if self.settings.debug:
                print("Added unique_id column to dataset using UUID4")

        # Limit documents if specified
        if self.settings.max_documents and len(df) > self.settings.max_documents:
            df = df.head(self.settings.max_documents)
            if self.settings.debug:
                print(f"Limited to {self.settings.max_documents} documents")

        # Save processed data to processed folder
        processed_dir = Path(self.settings.processed_data_path)
        processed_dir.mkdir(parents=True, exist_ok=True)

        # Get original filename and save processed version
        original_filename = Path(data_file).name
        processed_file = processed_dir / original_filename
        df.to_parquet(processed_file, index=False)

        if self.settings.debug:
            print(f"Saved processed data to: {processed_file}")

        # Convert to documents
        documents = self._convert_dataframe_to_documents(df)
        self.documents = documents

        if self.settings.debug:
            print(f"Preprocessed {len(documents)} documents")
            if documents:
                print(
                    f"Sample document content length: {len(documents[0].page_content)}"
                )

        return documents

    def load_processed_data(self) -> List[Document]:
        """Load data from processed parquet file."""
        if self.settings.debug:
            print("Loading processed data...")

        # Load processed parquet data
        processed_file = self.settings.get_processed_data_file_path()
        if not Path(processed_file).exists():
            if self.settings.debug:
                print("Processed file not found, running preprocessing...")
            return self.preprocess_data()

        df = pd.read_parquet(processed_file)

        # Limit documents if specified
        if self.settings.max_documents and len(df) > self.settings.max_documents:
            df = df.head(self.settings.max_documents)
            if self.settings.debug:
                print(f"Limited to {self.settings.max_documents} documents")

        # Convert to documents
        documents = self._convert_dataframe_to_documents(df)
        self.documents = documents

        if self.settings.debug:
            print(f"Loaded {len(documents)} processed documents")

        return documents

    def _convert_dataframe_to_documents(self, df: pd.DataFrame) -> List[Document]:
        """Convert DataFrame to Document objects."""
        documents = []
        for idx, row in df.iterrows():
            # Manually convert complex types to strings
            authors = row.get("authors", [])
            authors_str = (
                ", ".join(authors) if isinstance(authors, list) else str(authors)
            )

            keywords = row.get("keywords", [])
            keywords_str = (
                ", ".join(keywords) if isinstance(keywords, list) else str(keywords)
            )

            date = row.get("date")
            date_str = date.isoformat() if hasattr(date, "isoformat") else str(date)

            # Combine headline, keywords and brief for better retrieval
            #   - depending on the use case also 'content' might be added
            content_parts = []
            if pd.notna(row.get("headline")):
                content_parts.append(f"Headline: {row['headline']}")
            if pd.notna(row.get("brief")):
                content_parts.append(f"Brief: {row['brief']}")
            # if pd.notna(row.get('content')):
            #     content_parts.append(f"Content: {row['content']}")

            combined_content = "\n\n".join(content_parts)

            # Create document with metadata
            doc = Document(
                page_content=combined_content,
                metadata={
                    "unique_id": row.get("unique_id", str(idx)),
                    "url": row.get("url", ""),
                    "headline": row.get("headline", ""),
                    "brief": row.get("brief", ""),
                    "content": row.get("content", ""),
                    "authors": authors_str,
                    "keywords": keywords_str,
                    "category": row.get("category", ""),
                    "category_unclean": row.get("category_unclean", ""),
                    "date": date_str,
                    "comments_num": row.get("comments_num", 0),
                    "server": row.get("server", ""),
                    "document_id": idx,
                },
            )
            documents.append(doc)

        return documents

    def build_vector_store(self, force_rebuild: bool = False) -> None:
        """Build or load the vector store."""
        vector_db_path = Path(self.settings.vector_db_path)
        chroma_db_exists = (
            vector_db_path.exists() and (vector_db_path / "chroma.sqlite3").exists()
        )

        if force_rebuild or not chroma_db_exists:
            if self.settings.debug:
                if force_rebuild:
                    print("Force rebuilding vector store...")
                    print("Re-running preprocessing to replace processed data...")
                else:
                    print("Building new vector store (no existing database found)...")

            # When force rebuilding, always re-run preprocessing to replace data
            if force_rebuild:
                self.preprocess_data()
            else:
                # Load processed data if not already done
                if not self.documents:
                    self.load_processed_data()

            # Create vector store
            self.vector_store.create_from_documents(self.documents)
        else:
            if self.settings.debug:
                print("Loading existing vector store...")

            self.vector_store.load_existing()

    def search(
        self, query: str, k: Optional[int] = None, with_scores: bool = False
    ) -> List[Document]:
        """Search for relevant documents."""
        if not self.vector_store.vectorstore:
            raise ValueError(
                "Vector store not initialized. Call build_vector_store() first."
            )

        if with_scores:
            results = self.vector_store.similarity_search_with_score(query, k)
            # Convert tuples to documents with scores in metadata
            documents_with_scores = []
            for doc, score in results:
                doc.metadata["similarity_score"] = score
                documents_with_scores.append(doc)
            return documents_with_scores
        else:
            return self.vector_store.similarity_search(query, k)

    def get_retriever(self):
        """Get a retriever for use with LangChain chains."""
        if not self.vector_store.vectorstore:
            raise ValueError(
                "Vector store not initialized. Call build_vector_store() first."
            )

        return self.vector_store.get_retriever()

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the retrieval system."""
        stats = {
            "settings": {
                "chunk_size": self.settings.chunk_size,
                "chunk_overlap": self.settings.chunk_overlap,
                "retrieval_k": self.settings.retrieval_k,
                "max_documents": self.settings.max_documents,
            }
        }

        if self.vector_store.vectorstore:
            stats.update(self.vector_store.get_collection_info())

        return stats
