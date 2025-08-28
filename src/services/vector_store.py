"""
Vector store service for managing document embeddings and similarity search.

This module provides a clean interface to ChromaDB for storing and retrieving
document embeddings using semantic search.
"""

import hashlib
import json
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import logging

import chromadb
from chromadb.config import Settings as ChromaSettings
from openai import OpenAI

from src.models.schemas import DocumentChunk, DocumentSource
from src.core.config import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Service for generating text embeddings using OpenAI.
    
    This abstraction allows us to easily switch embedding providers
    or models without changing the vector store logic.
    """
    
    def __init__(self, api_key: str = None, model: str = None):
        """
        Initialize the embedding service.
        
        Args:
            api_key: OpenAI API key (defaults to config)
            model: Embedding model name (defaults to config)
        """
        self.api_key = api_key or settings.openai.api_key
        self.model = model or settings.openai.embedding_model
        
        if not self.api_key:
            raise ValueError("OpenAI API key is required for embedding service")
        
        self.client = OpenAI(api_key=self.api_key)
        
        logger.info(f"Initialized embedding service with model: {self.model}")
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            List of embedding vectors
            
        Raises:
            Exception: If embedding generation fails
        """
        if not texts:
            return []
        
        try:
            logger.debug(f"Generating embeddings for {len(texts)} texts")
            
            # Call OpenAI embeddings API
            response = self.client.embeddings.create(
                model=self.model,
                input=texts
            )
            
            # Extract embeddings from response
            embeddings = [item.embedding for item in response.data]
            
            logger.debug(f"Successfully generated {len(embeddings)} embeddings")
            return embeddings
            
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            raise Exception(f"Embedding generation failed: {str(e)}")
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text string to embed
            
        Returns:
            Embedding vector
        """
        embeddings = self.generate_embeddings([text])
        return embeddings[0] if embeddings else []
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings for this model."""
        return settings.get_embedding_dimensions()


class VectorStoreService:
    """
    Vector store service using ChromaDB for document storage and retrieval.
    
    This service provides:
    - Document indexing with embeddings
    - Semantic similarity search
    - Metadata filtering
    - Persistence management
    """
    
    def __init__(
        self, 
        store_path: str = None, 
        collection_name: str = None,
        embedding_service: EmbeddingService = None
    ):
        """
        Initialize the vector store service.
        
        Args:
            store_path: Path to store the vector database
            collection_name: Name of the document collection
            embedding_service: Service for generating embeddings
        """
        self.store_path = store_path or settings.vector_store.store_path
        self.collection_name = collection_name or settings.vector_store.collection_name
        self.embedding_service = embedding_service or EmbeddingService()
        
        # Ensure store directory exists
        Path(self.store_path).mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=self.store_path,
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Get or create collection
        self.collection = self._get_or_create_collection()
        
        logger.info(f"Initialized vector store at: {self.store_path}")
        logger.info(f"Collection: {self.collection_name}")
    
    def _get_or_create_collection(self):
        """Get existing collection or create a new one."""
        try:
            # Try to get existing collection
            collection = self.client.get_collection(name=self.collection_name)
            logger.info(f"Loaded existing collection: {self.collection_name}")
        except Exception:
            # Create new collection
            collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Product documents for RAG pipeline"}
            )
            logger.info(f"Created new collection: {self.collection_name}")
        
        return collection
    
    def add_documents(self, chunks: List[DocumentChunk]) -> int:
        """
        Add document chunks to the vector store.
        
        Args:
            chunks: List of document chunks to add
            
        Returns:
            Number of documents successfully added
            
        Raises:
            Exception: If adding documents fails
        """
        if not chunks:
            logger.warning("No chunks provided to add_documents")
            return 0
        
        logger.info(f"Adding {len(chunks)} document chunks to vector store")
        
        try:
            # Prepare data for ChromaDB
            ids = []
            documents = []
            metadatas = []
            embeddings = []
            
            # Extract texts for embedding generation
            texts_to_embed = [chunk.content for chunk in chunks]
            
            # Generate embeddings for all texts at once (more efficient)
            logger.debug("Generating embeddings for document chunks...")
            chunk_embeddings = self.embedding_service.generate_embeddings(texts_to_embed)
            
            # Prepare data structures
            for i, chunk in enumerate(chunks):
                ids.append(chunk.id)
                documents.append(chunk.content)
                
                # Prepare metadata (ChromaDB doesn't support nested dicts)
                metadata = {
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.metadata.get("chunk_index", 0),
                    "total_chunks": chunk.metadata.get("total_chunks", 1),
                    "source_file": chunk.metadata.get("source_file", ""),
                    "filename": chunk.metadata.get("filename", ""),
                    "file_size": chunk.metadata.get("file_size", 0),
                    "chunk_size": len(chunk.content)
                }
                metadatas.append(metadata)
                embeddings.append(chunk_embeddings[i])
            
            # Add to ChromaDB collection
            self.collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings
            )
            
            logger.info(f"Successfully added {len(chunks)} documents to vector store")
            return len(chunks)
            
        except Exception as e:
            logger.error(f"Failed to add documents to vector store: {e}")
            raise Exception(f"Vector store add operation failed: {str(e)}")
    
    def search_similar(
        self, 
        query: str, 
        top_k: int = None,
        similarity_threshold: float = None,
        metadata_filter: Dict[str, Any] = None
    ) -> List[DocumentSource]:
        """
        Search for documents similar to the query.
        
        Args:
            query: Search query text
            top_k: Number of results to return
            similarity_threshold: Minimum similarity score
            metadata_filter: Metadata filters to apply
            
        Returns:
            List of similar document sources
        """
        top_k = top_k or settings.rag.top_k_documents
        similarity_threshold = similarity_threshold or settings.rag.similarity_threshold
        
        if not query.strip():
            logger.warning("Empty query provided to search_similar")
            return []
        
        logger.debug(f"Searching for similar documents: query='{query[:50]}...', top_k={top_k}")
        
        try:
            # Generate embedding for the query
            query_embedding = self.embedding_service.generate_embedding(query)
            
            # Perform similarity search
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=metadata_filter,
                include=["documents", "metadatas", "distances"]
            )
            
            # Convert results to DocumentSource objects
            document_sources = []
            
            if results["documents"] and results["documents"][0]:
                documents = results["documents"][0]
                metadatas = results["metadatas"][0]
                distances = results["distances"][0]
                
                for i, (doc, metadata, distance) in enumerate(zip(documents, metadatas, distances)):
                    # Convert distance to similarity score (ChromaDB uses L2 distance)
                    # Similarity = 1 / (1 + distance) - this gives values between 0 and 1
                    similarity_score = 1.0 / (1.0 + distance)
                    
                    # Filter by similarity threshold
                    if similarity_score < similarity_threshold:
                        continue
                    
                    # Create document source
                    source = DocumentSource(
                        id=metadata.get("document_id", f"unknown_{i}"),
                        filename=metadata.get("filename", "unknown"),
                        content_preview=doc[:200] if len(doc) > 200 else doc,
                        similarity_score=similarity_score,
                        chunk_index=metadata.get("chunk_index", 0)
                    )
                    
                    document_sources.append(source)
            
            logger.debug(f"Found {len(document_sources)} similar documents above threshold")
            return document_sources
            
        except Exception as e:
            logger.error(f"Failed to search similar documents: {e}")
            raise Exception(f"Vector store search failed: {str(e)}")
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store collection.
        
        Returns:
            Dictionary with collection statistics
        """
        try:
            count = self.collection.count()
            
            stats = {
                "total_documents": count,
                "collection_name": self.collection_name,
                "store_path": self.store_path,
                "embedding_model": self.embedding_service.model,
                "embedding_dimension": self.embedding_service.get_embedding_dimension()
            }
            
            logger.debug(f"Collection stats: {stats}")
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get collection stats: {e}")
            return {"error": str(e)}
    
    def delete_collection(self) -> bool:
        """
        Delete the entire collection (use with caution).
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self.client.delete_collection(name=self.collection_name)
            logger.info(f"Deleted collection: {self.collection_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete collection: {e}")
            return False
    
    def reset_collection(self) -> bool:
        """
        Reset the collection (delete and recreate).
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Delete existing collection
            self.delete_collection()
            
            # Recreate collection
            self.collection = self._get_or_create_collection()
            
            logger.info(f"Reset collection: {self.collection_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to reset collection: {e}")
            return False
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform a health check on the vector store.
        
        Returns:
            Dictionary with health status
        """
        try:
            # Test basic operations
            stats = self.get_collection_stats()
            
            # Test embedding generation
            test_embedding = self.embedding_service.generate_embedding("test")
            
            health_status = {
                "status": "healthy",
                "vector_store": "operational",
                "embedding_service": "operational",
                "collection_exists": True,
                "total_documents": stats.get("total_documents", 0),
                "embedding_dimension": len(test_embedding)
            }
            
            logger.info("Vector store health check passed")
            return health_status
            
        except Exception as e:
            logger.error(f"Vector store health check failed: {e}")
            return {
                "status": "unhealthy",
                "error": str(e),
                "vector_store": "error",
                "embedding_service": "error"
            }