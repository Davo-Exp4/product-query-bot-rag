"""
API routes for the RAG pipeline endpoints.
"""

import logging
import time
from typing import Dict, Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Body

from src.models.schemas import QueryRequest, QueryResponse, ErrorResponse
from src.core.rag_pipeline import RAGPipeline
from src.services.vector_store import VectorStoreService
from src.api.dependencies import get_rag_pipeline, get_vector_store

logger = logging.getLogger(__name__)

# Create router
router = APIRouter()


@router.post("/query", response_model=QueryResponse, tags=["queries"])
async def process_query(
    request: QueryRequest,
    rag_pipeline: RAGPipeline = Depends(get_rag_pipeline)
) -> QueryResponse:
    """Process a user query through the RAG pipeline."""
    start_time = time.time()
    
    try:
        logger.info(f"Processing query for user {request.user_id}")
        
        # Validate request
        if not request.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        
        if len(request.query) > 1000:
            raise HTTPException(status_code=400, detail="Query too long")
        
        # Process query
        response = rag_pipeline.process_query(request)
        
        processing_time = time.time() - start_time
        logger.info(f"Query processed successfully in {processing_time:.3f}s")
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        processing_time = time.time() - start_time
        logger.error(f"Query processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process query: {str(e)}")


@router.get("/queries/examples", tags=["queries"])
async def get_example_queries() -> Dict[str, Any]:
    """Get example queries by category."""
    return {
        "features": [
            "What are the key features of wireless headphones?",
            "Tell me about the smart watch health monitoring capabilities"
        ],
        "specifications": [
            "What are the technical specifications of the smartphone?",
            "Tell me about the laptop's processor and graphics card"
        ],
        "pricing": [
            "How much does the smart watch cost?",
            "What's the price range for gaming laptops?"
        ]
    }


@router.get("/documents/stats", tags=["system"])
async def get_document_stats(
    vector_store: VectorStoreService = Depends(get_vector_store)
) -> Dict[str, Any]:
    """Get document statistics."""
    try:
        stats = vector_store.get_collection_stats()
        health = vector_store.health_check()
        
        return {
            "collection_stats": stats,
            "health_status": health.get("status", "unknown"),
            "timestamp": time.time()
        }
    except Exception as e:
        logger.error(f"Failed to get document stats: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve document statistics")


@router.post("/documents/search", tags=["system"])
async def search_documents(
    query: str = Body(..., embed=True),
    top_k: int = Body(5, embed=True),
    threshold: float = Body(0.1, embed=True),
    vector_store: VectorStoreService = Depends(get_vector_store)
) -> Dict[str, Any]:
    """Perform direct document search."""
    try:
        if not query.strip():
            raise HTTPException(status_code=400, detail="Search query cannot be empty")
        
        if top_k < 1 or top_k > 20:
            raise HTTPException(status_code=400, detail="top_k must be between 1 and 20")
        
        start_time = time.time()
        results = vector_store.search_similar(
            query=query,
            top_k=top_k,
            similarity_threshold=threshold
        )
        search_time = time.time() - start_time
        
        formatted_results = []
        for result in results:
            formatted_results.append({
                "id": result.id,
                "filename": result.filename,
                "similarity_score": result.similarity_score,
                "content_preview": result.content_preview,
                "chunk_index": result.chunk_index
            })
        
        return {
            "query": query,
            "results": formatted_results,
            "total_results": len(formatted_results),
            "search_time": search_time,
            "timestamp": time.time()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Document search failed: {e}")
        raise HTTPException(status_code=500, detail=f"Document search failed: {str(e)}")


@router.get("/pipeline/health", tags=["system"])
async def pipeline_health(
    rag_pipeline: RAGPipeline = Depends(get_rag_pipeline)
) -> Dict[str, Any]:
    """Get pipeline health information."""
    try:
        health = rag_pipeline.health_check()
        return {
            "pipeline_health": health,
            "timestamp": time.time()
        }
    except Exception as e:
        logger.error(f"Pipeline health check failed: {e}")
        raise HTTPException(status_code=500, detail="Pipeline health check failed")


@router.get("/pipeline/info", tags=["system"])
async def pipeline_info(
    rag_pipeline: RAGPipeline = Depends(get_rag_pipeline)
) -> Dict[str, Any]:
    """Get pipeline information."""
    try:
        info = rag_pipeline.get_pipeline_info()
        return {
            "pipeline_info": info,
            "api_version": "1.0.0",
            "timestamp": time.time()
        }
    except Exception as e:
        logger.error(f"Failed to get pipeline info: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve pipeline information")


@router.post("/pipeline/test", tags=["system"])
async def test_pipeline(
    test_query: Optional[str] = Body("What products are available?", embed=True),
    rag_pipeline: RAGPipeline = Depends(get_rag_pipeline)
) -> Dict[str, Any]:
    """Test the pipeline functionality."""
    try:
        start_time = time.time()
        
        request = QueryRequest(
            user_id="test_user",
            query=test_query or "What products are available?",
            include_sources=True
        )
        
        response = rag_pipeline.process_query(request)
        total_time = time.time() - start_time
        
        return {
            "test_status": "passed" if response.status.value == "completed" else "failed",
            "test_query": request.query,
            "response_preview": response.response[:200] + "..." if len(response.response) > 200 else response.response,
            "processing_time": response.processing_time,
            "total_time": total_time,
            "sources_found": len(response.sources),
            "timestamp": time.time()
        }
        
    except Exception as e:
        logger.error(f"Pipeline test failed: {e}")
        return {
            "test_status": "failed",
            "error": str(e),
            "timestamp": time.time()
        }