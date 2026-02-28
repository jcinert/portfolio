"""
Configuration management for the news retrieval system.
Loads secrets from .env file and configuration from config.json.
"""
import os
import json
from pathlib import Path
from typing import Optional, Dict, Any, List
from dotenv import load_dotenv


class Settings:
    """Configuration settings loaded from environment variables and config.json."""
    
    def __init__(self, env_file: Optional[str] = None, config_file: Optional[str] = None):
        """Initialize settings from environment file and config.json."""
        # Load environment variables first
        if env_file:
            load_dotenv(env_file)
        else:
            load_dotenv()
        
        # Load configuration from JSON file
        if config_file is None:
            config_file = Path(__file__).parent.parent / "config.json"
        
        self.config_file = Path(config_file)
        self.config = self._load_config()
        
        # Load secrets from environment
        self._load_secrets()
        
        # Process paths and validate
        self._process_paths()
        self._validate_settings()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from JSON file."""
        if not self.config_file.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_file}")
        
        with open(self.config_file, 'r') as f:
            config = json.load(f)
        
        return config
    
    def _load_secrets(self):
        """Load secrets from environment variables."""
        # Google Gemini API
        self.google_api_key = os.getenv("GOOGLE_API_KEY")
        
        # Azure OpenAI API
        self.azure_openai_api_key = os.getenv("AZURE_OPENAI_API_KEY")
        self.azure_openai_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        self.azure_openai_api_version = os.getenv("AZURE_OPENAI_API_VERSION")
        
        # Database URLs (optional)
        self.chroma_db_url = os.getenv("CHROMA_DB_URL")
        self.postgres_url = os.getenv("POSTGRES_URL")
        
        # External API URLs and keys
        self.news_api_url = os.getenv("NEWS_API_URL")
        self.news_api_key = os.getenv("NEWS_API_KEY")
        
        # Monitoring and logging URLs
        self.logging_webhook_url = os.getenv("LOGGING_WEBHOOK_URL")
        self.monitoring_endpoint = os.getenv("MONITORING_ENDPOINT")
        
        # Additional API keys
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
    
    def _process_paths(self):
        """Process and resolve paths in configuration."""
        # Get project root directory
        project_root = Path(__file__).parent.parent
        
        # Process vector_db path
        vector_db_config = self.config.get('vector_db', {})
        if 'vector_db_path' in vector_db_config:
            vector_db_config['vector_db_path'] = str((project_root / vector_db_config['vector_db_path']).resolve())
        
        # Process data path
        doc_loading = self.config.get('document_loading', {})
        if 'data_path' in doc_loading:
            doc_loading['data_path'] = str((project_root / doc_loading['data_path']).resolve())
        if 'processed_data_path' in doc_loading:
            doc_loading['processed_data_path'] = str((project_root / doc_loading['processed_data_path']).resolve())
        
        # Process transcript path
        if 'transcript_file_path' in self.config:
            self.config['transcript_file_path'] = str((project_root / self.config['transcript_file_path']).resolve())
        
        # Process log file path
        logging_config = self.config.get('logging', {})
        if 'file' in logging_config:
            log_path = project_root / logging_config['file']
            log_path.parent.mkdir(parents=True, exist_ok=True)
            logging_config['file'] = str(log_path.resolve())
        
        # Process evaluation data path
        evaluation_config = self.config.get('evaluation', {})
        if 'data_path' in evaluation_config:
            evaluation_config['data_path'] = str((project_root / evaluation_config['data_path']).resolve())
    
    def _validate_settings(self):
        """Validate that required settings are present."""
        # Validate embedding provider credentials
        embedding_provider = self.embedding_provider
        if embedding_provider == "azure":
            if not self.azure_openai_api_key:
                raise ValueError("AZURE_OPENAI_API_KEY is required when using Azure embeddings")
            if not self.azure_openai_endpoint:
                raise ValueError("AZURE_OPENAI_ENDPOINT is required when using Azure embeddings")
        elif embedding_provider == "google":
            if not self.google_api_key:
                raise ValueError("GOOGLE_API_KEY is required when using Google embeddings")
        
        # Validate required config sections
        required_sections = ['vector_db', 'document_loading', 'embedding']
        for section in required_sections:
            if section not in self.config:
                raise ValueError(f"Required config section '{section}' not found in config.json")
    
    # Convenience properties for easy access
    @property
    def debug(self) -> bool:
        """Debug mode setting."""
        return self.config.get('debug', False)
    
    @property
    def json_logging(self) -> bool:
        """JSON logging setting."""
        return self.config.get('json_logging', False)
    
    @property
    def transcript_file_path(self) -> str:
        """Transcript file path."""
        return self.config.get('transcript_file_path', 'transcripts')
    
    @property
    def vector_db_path(self) -> str:
        """Vector database path."""
        return self.config.get('vector_db', {}).get('vector_db_path', './vector_db')
    
    @property
    def chroma_collection_name(self) -> str:
        """ChromaDB collection name."""
        return self.config.get('vector_db', {}).get('collection_name', 'news_articles')
    
    @property
    def data_path(self) -> str:
        """Data directory path."""
        return self.config.get('document_loading', {}).get('data_path', 'data/raw')
    
    @property
    def processed_data_path(self) -> str:
        """Processed data directory path."""
        return self.config.get('document_loading', {}).get('processed_data_path', 'data/processed')
    
    @property
    def parquet_file(self) -> str:
        """Parquet file name."""
        return self.config.get('document_loading', {}).get('parquet_file', '0000.parquet')
    
    @property
    def chunk_size(self) -> int:
        """Document chunk size."""
        return self.config.get('document_loading', {}).get('chunk_size', 1000)
    
    @property
    def chunk_overlap(self) -> int:
        """Document chunk overlap."""
        return self.config.get('document_loading', {}).get('chunk_overlap', 200)
    
    @property
    def max_documents(self) -> int:
        """Maximum number of documents to process."""
        return self.config.get('document_loading', {}).get('max_documents', 1000)
    
    @property
    def retrieval_k(self) -> int:
        """Default number of documents to retrieve."""
        return self.config.get('retrieval', {}).get('default_k', 5)
    
    @property
    def retrieval_search_type(self) -> str:
        """Retrieval search type."""
        return self.config.get('vector_db', {}).get('retriever_search_type', 'similarity')
    
    @property
    def google_embedding_model(self) -> str:
        """Google embedding model."""
        return self.config.get('embedding', {}).get('model', 'models/embedding-001')
    
    @property
    def google_llm_model(self) -> str:
        """Google LLM model."""
        return self.config.get('llm', {}).get('model', 'gemini-2.0-flash')
    
    # LLM properties
    @property
    def llm_provider(self) -> str:
        """LLM provider."""
        return self.config.get('llm', {}).get('provider', 'azure')
    
    @property
    def azure_llm_deployment(self) -> str:
        """Azure LLM deployment name."""
        return self.config.get('llm', {}).get('azure_llm_deployment', 'gpt-4o')
    
    @property
    def llm_temperature(self) -> float:
        """LLM temperature."""
        return self.config.get('llm', {}).get('temperature', 0.3)
    
    @property
    def llm_max_tokens(self) -> int:
        """LLM max tokens."""
        return self.config.get('llm', {}).get('max_tokens', 50)
    
    # Vector DB properties
    @property
    def use_offline_vector_db(self) -> bool:
        """Use offline vector database."""
        return self.config.get('vector_db', {}).get('use_offline_vector_db', True)
    
    @property
    def context_source(self) -> str:
        """Context source type."""
        return self.config.get('vector_db', {}).get('context_source', 'file')
    
    @property
    def retriever_num_docs(self) -> int:
        """Number of documents for retriever."""
        return self.config.get('vector_db', {}).get('retriever_num_docs', 5)
    
    # Document loading properties
    @property
    def file_types(self) -> List[str]:
        """Supported file types."""
        return self.config.get('document_loading', {}).get('file_types', ['parquet'])
    
    @property
    def use_multithreading(self) -> bool:
        """Use multithreading for document loading."""
        return self.config.get('document_loading', {}).get('use_multithreading', True)
    
    @property
    def preserve_metadata(self) -> bool:
        """Preserve document metadata."""
        return self.config.get('document_loading', {}).get('preserve_metadata', True)
    
    # Embedding properties
    @property
    def embedding_provider(self) -> str:
        """Embedding provider."""
        return self.config.get('embedding', {}).get('provider', 'azure')
    
    @property
    def azure_embedding_deployment(self) -> str:
        """Azure embedding deployment name."""
        return self.config.get('embedding', {}).get('azure_embedding_deployment', 'text-embedding-3-large')
    
    @property
    def embedding_chunk_size(self) -> int:
        """Embedding chunk size."""
        return self.config.get('embedding', {}).get('chunk_size', 16)
    
    @property
    def embedding_max_retries(self) -> int:
        """Maximum retries for embedding."""
        return self.config.get('embedding', {}).get('max_retries', 3)
    
    @property
    def manual_max_retries(self) -> int:
        """Manual maximum retries."""
        return self.config.get('embedding', {}).get('manual_max_retries', 2)
    
    @property
    def manual_retry_delay_seconds(self) -> int:
        """Manual retry delay in seconds."""
        return self.config.get('embedding', {}).get('manual_retry_delay_seconds', 10)
    
    # Retrieval properties
    @property
    def max_k(self) -> int:
        """Maximum number of documents to retrieve."""
        return self.config.get('retrieval', {}).get('max_k', 20)
    
    @property
    def similarity_threshold(self) -> float:
        """Similarity threshold for retrieval."""
        return self.config.get('retrieval', {}).get('similarity_threshold', 0.7)
    
    @property
    def enable_reranking(self) -> bool:
        """Enable reranking of results."""
        return self.config.get('retrieval', {}).get('enable_reranking', False)
    
    # API properties
    @property
    def api_host(self) -> str:
        """API host."""
        return self.config.get('api', {}).get('host', '0.0.0.0')
    
    @property
    def api_port(self) -> int:
        """API port."""
        return self.config.get('api', {}).get('port', 8000)
    
    @property
    def api_reload(self) -> bool:
        """API reload setting."""
        return self.config.get('api', {}).get('reload', False)
    
    @property
    def api_workers(self) -> int:
        """Number of API workers."""
        return self.config.get('api', {}).get('workers', 1)
    
    @property
    def cors_origins(self) -> List[str]:
        """CORS origins."""
        return self.config.get('api', {}).get('cors_origins', ['*'])
    
    @property
    def rate_limit_requests_per_minute(self) -> int:
        """Rate limit requests per minute."""
        return self.config.get('api', {}).get('rate_limit', {}).get('requests_per_minute', 60)
    
    @property
    def rate_limit_burst_size(self) -> int:
        """Rate limit burst size."""
        return self.config.get('api', {}).get('rate_limit', {}).get('burst_size', 10)
    
    # Evaluation properties
    @property
    def evaluation_data_path(self) -> str:
        """Evaluation data directory path."""
        return self.config.get('evaluation', {}).get('data_path', 'data/evaluation')
    
    @property
    def golden_set_file(self) -> str:
        """Golden set file name."""
        return self.config.get('evaluation', {}).get('golden_set_file', 'golden_set.jsonl')
    
    @property
    def evaluation_default_num_samples(self) -> int:
        """Default number of samples for evaluation generation."""
        return self.config.get('evaluation', {}).get('generation', {}).get('default_num_samples', 20)
    
    @property
    def evaluation_random_seed(self) -> int:
        """Random seed for evaluation generation."""
        return self.config.get('evaluation', {}).get('generation', {}).get('random_seed', 42)
    
    @property
    def evaluation_max_query_length(self) -> int:
        """Maximum query length for evaluation generation."""
        return self.config.get('evaluation', {}).get('generation', {}).get('max_query_length', 50)
    
    # Logging properties
    @property
    def logging_level(self) -> str:
        """Logging level."""
        return self.config.get('logging', {}).get('level', 'INFO')
    
    @property
    def logging_format(self) -> str:
        """Logging format."""
        return self.config.get('logging', {}).get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    @property
    def logging_file(self) -> str:
        """Logging file path."""
        return self.config.get('logging', {}).get('file', 'logs/retrieval_system.log')
    
    @property
    def logging_max_size(self) -> str:
        """Logging max file size."""
        return self.config.get('logging', {}).get('max_size', '10MB')
    
    @property
    def logging_backup_count(self) -> int:
        """Logging backup count."""
        return self.config.get('logging', {}).get('backup_count', 5)
    
    def get_data_file_path(self) -> str:
        """Get the full path to the parquet data file."""
        return str(Path(self.data_path) / self.parquet_file)
    
    def get_processed_data_file_path(self) -> str:
        """Get the full path to the processed parquet data file."""
        return str(Path(self.processed_data_path) / self.parquet_file)
    
    def get_evaluation_file_path(self, filename: str) -> str:
        """Get the full path to an evaluation file."""
        return str(Path(self.evaluation_data_path) / filename)
    
    def get_config_section(self, section: str) -> Dict[str, Any]:
        """Get a specific configuration section."""
        return self.config.get(section, {})
    
    def get_rate_limit_config(self) -> Dict[str, int]:
        """Get rate limit configuration."""
        return self.config.get('api', {}).get('rate_limit', {
            'requests_per_minute': 60,
            'burst_size': 10
        })
    
    def get_secret(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Get a secret value from environment variables."""
        return os.getenv(key, default)
    
    def __repr__(self):
        """String representation of settings."""
        return f"Settings(debug={self.debug}, max_docs={self.max_documents}, chunk_size={self.chunk_size})"