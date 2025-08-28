#!/usr/bin/env python3
"""
Script to run the FastAPI server with proper initialization.
This handles data setup and server startup.
"""

import sys
import os
import subprocess
import time
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.document_loader import create_sample_documents
from src.services.vector_store import VectorStoreService
from src.core.config import settings


def initialize_system():
    """Initialize the RAG system with sample data."""
    print("Initializing RAG System...")
    print("-" * 30)
    
    try:
        # Step 1: Create sample documents
        print("1. Creating sample documents...")
        create_sample_documents()
        print("   Sample documents created successfully")
        
        # Step 2: Initialize vector store
        print("2. Initializing vector store...")
        vector_store = VectorStoreService()
        
        # Check if we already have data
        stats = vector_store.get_collection_stats()
        existing_docs = stats.get('total_documents', 0)
        
        if existing_docs > 0:
            print(f"   Found {existing_docs} existing documents")
            response = input("   Reinitialize vector store? (y/n): ").lower().strip()
            if response == 'y':
                vector_store.reset_collection()
                existing_docs = 0
        
        # Step 3: Load and index documents if needed
        if existing_docs == 0:
            print("3. Loading and indexing documents...")
            from src.utils.document_loader import DocumentLoader
            
            loader = DocumentLoader()
            chunks = loader.load_documents_from_directory("data/documents")
            
            added_count = vector_store.add_documents(chunks)
            print(f"   Indexed {added_count} document chunks")
        else:
            print("3. Using existing document index")
        
        # Step 4: Verify system health
        print("4. Performing health check...")
        health = vector_store.health_check()
        
        if health.get("status") != "healthy":
            print(f"   WARNING: Vector store health check failed: {health}")
            return False
        
        print("   System health: OK")
        print("\nRAG system initialized successfully!")
        return True
        
    except Exception as e:
        print(f"   ERROR: System initialization failed: {e}")
        return False


def run_development_server():
    """Run the FastAPI development server."""
    print("\nStarting FastAPI Development Server...")
    print("-" * 35)
    
    # Configuration from settings
    host = settings.api.host
    port = settings.api.port
    reload = settings.api.reload
    log_level = settings.api.log_level
    
    print(f"Host: {host}")
    print(f"Port: {port}")
    print(f"Reload: {reload}")
    print(f"Log Level: {log_level}")
    
    # Build uvicorn command
    cmd = [
        "uvicorn",
        "src.api.main:app",
        "--host", host,
        "--port", str(port),
        "--log-level", log_level
    ]
    
    if reload:
        cmd.append("--reload")
    
    print(f"\nCommand: {' '.join(cmd)}")
    print(f"API will be available at: http://{host}:{port}")
    print(f"Documentation: http://{host}:{port}/docs")
    print(f"OpenAPI Schema: http://{host}:{port}/openapi.json")
    
    print("\nPress Ctrl+C to stop the server")
    print("-" * 50)
    
    try:
        # Run uvicorn
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\nServer stopped by user")
    except subprocess.CalledProcessError as e:
        print(f"Server failed to start: {e}")
        return False
    except FileNotFoundError:
        print("ERROR: uvicorn not found. Install with: pip install uvicorn[standard]")
        return False
    
    return True


def main():
    """Main script execution."""
    print("FastAPI Server Startup Script")
    print("=" * 40)
    
    # Check if uvicorn is available
    try:
        subprocess.run(["uvicorn", "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("ERROR: uvicorn not installed")
        print("Install with: pip install uvicorn[standard]")
        return False
    
    # Initialize system
    if not initialize_system():
        print("FATAL: System initialization failed")
        return False
    
    # Ask user if they want to start the server
    response = input("\nStart the API server now? (y/n): ").lower().strip()
    if response != 'y':
        print("System initialized. You can start the server later with:")
        print("uvicorn src.api.main:app --reload")
        return True
    
    # Run server
    return run_development_server()


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)