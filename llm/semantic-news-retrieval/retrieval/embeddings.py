"""
Embedding generation using Azure OpenAI embeddings.
"""
import time
from typing import List, Optional
from langchain_openai import AzureOpenAIEmbeddings
from openai import APIError  # Import the specific error for better handling
from config.settings import Settings

class EmbeddingGenerator:
    """Handles embedding generation using Azure OpenAI with built-in retries."""

    def __init__(self, settings: Settings):
        """Initialize the embedding generator for Azure OpenAI."""
        self.settings = settings
        embedding_config = settings.get_config_section('embedding')
        
        # Azure's client handles batching via the 'chunk_size' parameter.
        # It also has built-in retry logic which is generally sufficient.
        self.embeddings = AzureOpenAIEmbeddings(
            azure_deployment=settings.azure_embedding_deployment, # Get deployment name from settings
            chunk_size=embedding_config.get('chunk_size', 16), # Azure's recommended default is 16
            max_retries=embedding_config.get('max_retries', 3)
        )
        
        # Manual retry parameters for catastrophic failures
        self.manual_max_retries = embedding_config.get('manual_max_retries', 2)
        self.manual_retry_delay = embedding_config.get('manual_retry_delay_seconds', 10.0)

    def embed_documents(self, texts: List[str]) -> Optional[List[List[float]]]:
        """
        Generate embeddings for a list of documents.
        This method leverages the robust built-in batching and retry
        mechanism of the AzureOpenAIEmbeddings client.
        """
        if not texts:
            return []
            
        if self.settings.debug:
            print(f"Generating embeddings for {len(texts)} documents using Azure OpenAI...")

        # Add a manual retry loop for cases where the built-in retries fail
        for attempt in range(self.manual_max_retries):
            try:
                # The client automatically handles batching and retries for transient errors
                return self.embeddings.embed_documents(texts)
            
            except APIError as e:
                # Catching specific API errors, especially rate limit ones
                if "Too Many Requests" in str(e) or "429" in str(e):
                    wait_time = (2 ** attempt) * self.manual_retry_delay
                    if self.settings.debug:
                        print(f"Azure rate limit hit (manual retry {attempt + 1}). Waiting {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                else:
                    print(f"Azure API Error (not retrying): {e}")
                    return None
            except Exception as e:
                print(f"An unexpected error occurred during embedding: {e}")
                return None
        
        if self.settings.debug:
            print(f"All manual retry attempts failed for document embedding.")
        return None

    def embed_query(self, text: str) -> Optional[List[float]]:
        """Generate embedding for a single query."""
        if self.settings.debug:
            print(f"Generating query embedding for: {text[:50]}...")
            
        try:
            # The client's built-in retries are usually sufficient for single queries
            return self.embeddings.embed_query(text)
        except APIError as e:
            print(f"Azure API Error during query embedding: {e}")
            return None
        except Exception as e:
            print(f"An unexpected error occurred during query embedding: {e}")
            return None

