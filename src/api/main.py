"""
FastAPI application for the RAG pipeline API.

This module provides the main FastAPI application with:
- OpenAPI documentation
- CORS middleware
- Health check endpoints
- Error handling
- Request/response logging
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Dict, Any

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.openapi.utils import get_openapi

from src.core.config import settings
from src.core.rag_pipeline import RAGPipeline
from src.api.routes import router
from src.services.vector_store import VectorStoreService
from src.api.dependencies import set_rag_pipeline, set_vector_store

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.api.log_level.upper()),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Global variables for dependency injection
rag_pipeline: RAGPipeline = None
vector_store: VectorStoreService = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager for startup and shutdown.
    
    This handles:
    - Application initialization
    - Resource cleanup
    - Health check setup
    """
    global rag_pipeline, vector_store
    
    # Startup
    logger.info("Starting RAG Pipeline API...")
    
    try:
        # Initialize vector store
        logger.info("Initializing vector store...")
        vector_store = VectorStoreService()
        
        # Perform health check
        health = vector_store.health_check()
        if health.get("status") != "healthy":
            logger.error(f"Vector store health check failed: {health}")
            raise RuntimeError("Vector store initialization failed")
        
        # Initialize RAG pipeline
        logger.info("Initializing RAG pipeline...")
        rag_pipeline = RAGPipeline(vector_store=vector_store)
        
        # Set global instances for dependency injection
        set_rag_pipeline(rag_pipeline)
        set_vector_store(vector_store)
        
        # Perform pipeline health check
        pipeline_health = rag_pipeline.health_check()
        if pipeline_health.get("overall_status") != "healthy":
            logger.error(f"RAG pipeline health check failed: {pipeline_health}")
            raise RuntimeError("RAG pipeline initialization failed")
        
        # Log startup success
        stats = vector_store.get_collection_stats()
        logger.info(f"API started successfully!")
        logger.info(f"Vector store: {stats.get('total_documents', 0)} documents indexed")
        logger.info(f"Server: {settings.api.host}:{settings.api.port}")
        
    except Exception as e:
        logger.error(f"Failed to initialize application: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down RAG Pipeline API...")
    
    # Clear global instances
    set_rag_pipeline(None)
    set_vector_store(None)
    
    logger.info("Shutdown complete")


# Create FastAPI application
app = FastAPI(
    title="Product Query Bot - RAG Pipeline API",
    description="""
    A multi-agent Retrieval-Augmented Generation (RAG) pipeline for product queries.
    
    This API provides intelligent product information retrieval using:
    - Semantic document search with vector embeddings
    - Multi-agent architecture for query processing
    - LLM-powered response generation with source attribution
    - Real-time query processing with performance monitoring
    
    ## Features
    
    - **Semantic Search**: Find relevant products using natural language queries
    - **Source Attribution**: All responses include references to source documents
    - **Multi-Agent Processing**: Specialized agents for retrieval and response generation
    - **Quality Assurance**: Response validation and quality scoring
    - **Performance Monitoring**: Detailed processing metrics and health checks
    
    ## Usage
    
    Send queries to the `/query` endpoint with a user ID and natural language question.
    The system will search through product documents and provide contextual responses.
    """,
    version="1.0.0",
    contact={
        "name": "AI Developer",
        "email": "developer@example.com"
    },
    license_info={
        "name": "MIT",
        "url": "https://opensource.org/licenses/MIT"
    },
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all HTTP requests with processing time."""
    start_time = time.time()
    
    # Log request
    logger.info(f"Request: {request.method} {request.url.path}")
    
    # Process request
    response = await call_next(request)
    
    # Log response
    process_time = time.time() - start_time
    logger.info(f"Response: {response.status_code} in {process_time:.3f}s")
    
    # Add processing time header
    response.headers["X-Process-Time"] = str(process_time)
    
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler for unhandled errors."""
    logger.error(f"Unhandled exception on {request.url.path}: {exc}")
    
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "message": "An internal server error occurred. Please try again later.",
            "details": None,  # Don't expose internal error details in production
            "timestamp": time.time(),
            "path": str(request.url.path)
        }
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handler for HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": f"http_error_{exc.status_code}",
            "message": exc.detail,
            "timestamp": time.time(),
            "path": str(request.url.path)
        }
    )


# Include API routes
app.include_router(router, prefix="/api/v1")


# Root endpoint
@app.get(
    "/",
    summary="API Root",
    description="Get basic API information and health status"
)
async def read_root() -> Dict[str, Any]:
    """Get API root information."""
    return {
        "name": "Product Query Bot - RAG Pipeline API",
        "version": "1.0.0",
        "status": "operational",
        "documentation": "/docs",
        "health_check": "/health",
        "api_endpoints": "/api/v1"
    }


# Health check endpoint
@app.get(
    "/health",
    summary="Health Check",
    description="Comprehensive health check for all system components"
)
async def health_check() -> Dict[str, Any]:
    """Perform comprehensive health check."""
    try:
        if not rag_pipeline:
            return {
                "status": "unhealthy",
                "message": "RAG pipeline not initialized",
                "timestamp": time.time()
            }
        
        # Get detailed health information
        pipeline_health = rag_pipeline.health_check()
        
        return {
            "status": pipeline_health.get("overall_status", "unknown"),
            "components": pipeline_health.get("components", {}),
            "pipeline": pipeline_health.get("workflow_status", "unknown"),
            "timestamp": time.time(),
            "uptime": "operational"
        }
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "status": "unhealthy",
            "message": f"Health check failed: {str(e)}",
            "timestamp": time.time()
        }


# System information endpoint
@app.get(
    "/info",
    summary="System Information",
    description="Get detailed system information and statistics"
)
async def system_info() -> Dict[str, Any]:
    """Get comprehensive system information."""
    try:
        if not rag_pipeline:
            return {"error": "RAG pipeline not initialized"}
        
        # Get pipeline information
        pipeline_info = rag_pipeline.get_pipeline_info()
        
        return {
            "api_version": "1.0.0",
            "pipeline_info": pipeline_info,
            "configuration": {
                "host": settings.api.host,
                "port": settings.api.port,
                "log_level": settings.api.log_level,
                "openai_model": settings.openai.chat_model,
                "embedding_model": settings.openai.embedding_model
            },
            "timestamp": time.time()
        }
        
    except Exception as e:
        logger.error(f"System info request failed: {e}")
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve system information"
        )


def get_application() -> FastAPI:
    """Get the FastAPI application instance."""
    return app

# Custom OpenAPI schema
def custom_openapi():
    """Generate custom OpenAPI schema."""
    if app.openapi_schema:
        return app.openapi_schema
    
    openapi_schema = get_openapi(
        title="Product Query Bot - RAG Pipeline API",
        version="1.0.0",
        description=app.description,
        routes=app.routes,
    )
    
    # Add custom schema information
    openapi_schema["info"]["x-logo"] = {
        "url": "https://fastapi.tiangolo.com/img/logo-margin/logo-teal.png"
    }
    
    # Add server information
    openapi_schema["servers"] = [
        {
            "url": f"http://{settings.api.host}:{settings.api.port}",
            "description": "Development server"
        }
    ]
    
    # Add tags
    openapi_schema["tags"] = [
        {
            "name": "queries",
            "description": "Product query processing endpoints"
        },
        {
            "name": "system",
            "description": "System health and information endpoints"
        }
    ]
    
    app.openapi_schema = openapi_schema
    return app.openapi_schema


app.openapi = custom_openapi

# Make sure the app is available for uvicorn
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=settings.api.reload,
        log_level=settings.api.log_level
    )