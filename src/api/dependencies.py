"""
Dependency injection functions for FastAPI.

This module provides dependency injection functions to avoid circular imports
between main.py and routes.py.
"""

from fastapi import HTTPException
from src.core.rag_pipeline import RAGPipeline
from src.services.vector_store import VectorStoreService

# Global instances (will be initialized by main.py)
_rag_pipeline: RAGPipeline = None
_vector_store: VectorStoreService = None


def set_rag_pipeline(pipeline: RAGPipeline):
    """Set the global RAG pipeline instance."""
    global _rag_pipeline
    _rag_pipeline = pipeline


def set_vector_store(store: VectorStoreService):
    """Set the global vector store instance."""
    global _vector_store
    _vector_store = store


def get_rag_pipeline() -> RAGPipeline:
    """Get the RAG pipeline instance."""
    if not _rag_pipeline:
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline not available. Service starting up or experiencing issues."
        )
    return _rag_pipeline


def get_vector_store() -> VectorStoreService:
    """Get the vector store instance."""
    if not _vector_store:
        raise HTTPException(
            status_code=503,
            detail="Vector store not available. Service starting up or experiencing issues."
        )
    return _vector_store