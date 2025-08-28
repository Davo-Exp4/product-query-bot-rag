#!/usr/bin/env python3
"""
Simple script to run the FastAPI server directly.
"""

import sys
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Initialize sample data first
def setup_data():
    from src.utils.document_loader import create_sample_documents
    from src.services.vector_store import VectorStoreService
    from src.utils.document_loader import DocumentLoader
    
    try:
        print("Setting up sample data...")
        create_sample_documents()
        
        vector_store = VectorStoreService()
        stats = vector_store.get_collection_stats()
        
        if stats.get('total_documents', 0) == 0:
            print("Indexing documents...")
            loader = DocumentLoader()
            chunks = loader.load_documents_from_directory("data/documents")
            vector_store.add_documents(chunks)
            print(f"Indexed {len(chunks)} document chunks")
        else:
            print(f"Using existing {stats['total_documents']} documents")
            
        return True
    except Exception as e:
        print(f"Setup failed: {e}")
        return False

if __name__ == "__main__":
    if setup_data():
        print("Starting FastAPI server...")
        import uvicorn
        uvicorn.run(
            "src.api.main:app",
            host="0.0.0.0", 
            port=8000,
            reload=True,
            log_level="info"
        )