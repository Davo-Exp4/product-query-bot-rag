"""
Configuration management for the RAG pipeline.

This module centralizes all configuration using Pydantic for validation
and type safety. It follows the 12-factor app methodology for config management.
"""

from typing import Optional
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
import os
from pathlib import Path


class APIConfig(BaseModel):
    """API server configuration."""
    host: str = Field(default="0.0.0.0", description="API server host")
    port: int = Field(default=8000, description="API server port")
    reload: bool = Field(default=False, description="Enable hot reload in development")
    log_level: str = Field(default="info", description="Logging level")


class OpenAIConfig(BaseModel):
    """OpenAI service configuration."""
    api_key: str = Field(..., description="OpenAI API key")
    embedding_model: str = Field(
        default="text-embedding-3-small", 
        description="Model for generating embeddings"
    )
    chat_model: str = Field(
        default="gpt-4o", 
        description="Model for chat completion"
    )
    # Alternative models for different use cases
    fallback_model: str = Field(
        default="gpt-4o-mini",
        description="Fallback model if primary fails"
    )
    reasoning_model: str = Field(
        default="o4-mini",
        description="Model for complex reasoning tasks"
    )
    temperature: float = Field(
        default=0.1, 
        ge=0.0, 
        le=2.0, 
        description="Sampling temperature for generation"
    )
    max_tokens: int = Field(
        default=500, 
        gt=0, 
        le=4000, 
        description="Maximum tokens in response"
    )


class RAGConfig(BaseModel):
    """RAG pipeline configuration."""
    top_k_documents: int = Field(
        default=3, 
        gt=0, 
        le=10, 
        description="Number of documents to retrieve"
    )
    chunk_size: int = Field(
        default=1000, 
        gt=100, 
        le=2000, 
        description="Size of text chunks for processing"
    )
    chunk_overlap: int = Field(
        default=200, 
        ge=0, 
        description="Overlap between consecutive chunks"
    )
    similarity_threshold: float = Field(
        default=0.7, 
        ge=0.0, 
        le=1.0, 
        description="Minimum similarity score for retrieval"
    )


class VectorStoreConfig(BaseModel):
    """Vector store configuration."""
    store_path: str = Field(
        default="./chroma_db", 
        description="Path to vector store database"
    )
    collection_name: str = Field(
        default="product_documents", 
        description="Name of the document collection"
    )
    persist_directory: Optional[str] = Field(
        default=None, 
        description="Directory to persist vector store"
    )


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.
    
    This class automatically loads configuration from:
    1. Environment variables (highest priority)
    2. .env file (medium priority)  
    3. Default values (lowest priority)
    """
    
    # API Configuration
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    api_reload: bool = Field(default=False, alias="API_RELOAD")
    api_log_level: str = Field(default="info", alias="API_LOG_LEVEL")
    
    # OpenAI Configuration  
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_embedding_model: str = Field(
        default="text-embedding-3-small", 
        alias="OPENAI_EMBEDDING_MODEL"
    )
    openai_chat_model: str = Field(default="gpt-4o", alias="OPENAI_CHAT_MODEL")
    openai_fallback_model: str = Field(
        default="gpt-4o-mini", 
        alias="OPENAI_FALLBACK_MODEL"
    )
    openai_reasoning_model: str = Field(
        default="o4-mini", 
        alias="OPENAI_REASONING_MODEL"
    )
    openai_temperature: float = Field(
        default=0.1, 
        ge=0.0, 
        le=2.0, 
        alias="OPENAI_TEMPERATURE"
    )
    openai_max_tokens: int = Field(
        default=500, 
        gt=0, 
        le=4000, 
        alias="OPENAI_MAX_TOKENS"
    )
    
    # RAG Configuration
    rag_top_k_documents: int = Field(
        default=3, 
        gt=0, 
        le=10, 
        alias="RAG_TOP_K_DOCUMENTS"
    )
    rag_chunk_size: int = Field(
        default=1000, 
        gt=100, 
        le=2000, 
        alias="RAG_CHUNK_SIZE"
    )
    rag_chunk_overlap: int = Field(
        default=200, 
        ge=0, 
        alias="RAG_CHUNK_OVERLAP"
    )
    rag_similarity_threshold: float = Field(
        default=0.7, 
        ge=0.0, 
        le=1.0, 
        alias="RAG_SIMILARITY_THRESHOLD"
    )
    
    # Vector Store Configuration
    vector_store_store_path: str = Field(
        default="./chroma_db", 
        alias="VECTOR_STORE_STORE_PATH"
    )
    vector_store_collection_name: str = Field(
        default="product_documents", 
        alias="VECTOR_STORE_COLLECTION_NAME"
    )
    
    class Config:
        """Pydantic configuration."""
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
        # Allow extra fields to be ignored instead of raising an error
        extra = "ignore"
        
    @property
    def api(self) -> APIConfig:
        """Get API configuration."""
        return APIConfig(
            host=self.api_host,
            port=self.api_port,
            reload=self.api_reload,
            log_level=self.api_log_level
        )
    
    @property  
    def openai(self) -> OpenAIConfig:
        """Get OpenAI configuration."""
        return OpenAIConfig(
            api_key=self.openai_api_key,
            embedding_model=self.openai_embedding_model,
            chat_model=self.openai_chat_model,
            fallback_model=self.openai_fallback_model,
            reasoning_model=self.openai_reasoning_model,
            temperature=self.openai_temperature,
            max_tokens=self.openai_max_tokens
        )
    
    @property
    def rag(self) -> RAGConfig:
        """Get RAG configuration."""
        return RAGConfig(
            top_k_documents=self.rag_top_k_documents,
            chunk_size=self.rag_chunk_size,
            chunk_overlap=self.rag_chunk_overlap,
            similarity_threshold=self.rag_similarity_threshold
        )
    
    @property
    def vector_store(self) -> VectorStoreConfig:
        """Get vector store configuration."""
        return VectorStoreConfig(
            store_path=self.vector_store_store_path,
            collection_name=self.vector_store_collection_name
        )
        
    def validate_configuration(self) -> bool:
        """
        Validate critical configuration values.
        
        Returns:
            bool: True if configuration is valid
            
        Raises:
            ValueError: If critical configuration is missing
        """
        if not self.openai.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable.")
        
        if self.rag.chunk_overlap >= self.rag.chunk_size:
            raise ValueError("Chunk overlap must be less than chunk size.")
            
        # Validate vector store path
        vector_store_path = Path(self.vector_store.store_path)
        if not vector_store_path.parent.exists():
            vector_store_path.parent.mkdir(parents=True, exist_ok=True)
            
        return True
    
    def get_embedding_dimensions(self) -> int:
        """
        Get the embedding dimensions for the configured model.
        
        Returns:
            int: Embedding dimension size
        """
        embedding_dims = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
        }
        return embedding_dims.get(self.openai.embedding_model, 1536)


# Global settings instance
settings = Settings()

# Validate on import
try:
    settings.validate_configuration()
    print(f"Configuration loaded successfully")
    print(f"Using embedding model: {settings.openai.embedding_model}")
    print(f"Using chat model: {settings.openai.chat_model}")
    print(f"Vector store path: {settings.vector_store.store_path}")
except Exception as e:
    print(f"Configuration validation failed: {e}")
    raise