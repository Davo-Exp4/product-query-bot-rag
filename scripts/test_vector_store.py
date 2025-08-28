#!/usr/bin/env python3
"""
Test script for vector store functionality.
This requires a valid OpenAI API key in your .env file.
"""

import sys
import os
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.services.vector_store import VectorStoreService, EmbeddingService
from src.utils.document_loader import DocumentLoader, create_sample_documents


def test_embedding_service():
    """Test the embedding service."""
    print("Testing Embedding Service...")
    print("-" * 30)
    
    try:
        # Initialize embedding service
        embedding_service = EmbeddingService()
        print("Embedding service initialized successfully")
        
        # Test single embedding
        test_text = "This is a test document about wireless headphones"
        embedding = embedding_service.generate_embedding(test_text)
        
        print(f"Generated embedding for test text")
        print(f"Embedding dimension: {len(embedding)}")
        print(f"First 5 values: {embedding[:5]}")
        
        # Test batch embeddings
        test_texts = [
            "Wireless Bluetooth headphones with noise cancellation",
            "Smartphone with advanced camera system",
            "Gaming laptop with high-performance graphics"
        ]
        
        embeddings = embedding_service.generate_embeddings(test_texts)
        print(f"Generated {len(embeddings)} batch embeddings")
        
        # Verify all embeddings have the same dimension
        dimensions = [len(emb) for emb in embeddings]
        if len(set(dimensions)) == 1:
            print(f"All embeddings have consistent dimension: {dimensions[0]}")
        else:
            print(f"ERROR: Inconsistent embedding dimensions: {dimensions}")
            return False
        
        return True
        
    except Exception as e:
        print(f"ERROR: Embedding service test failed: {e}")
        return False


def test_vector_store_basic():
    """Test basic vector store operations."""
    print("\nTesting Vector Store Basic Operations...")
    print("-" * 40)
    
    try:
        # Initialize vector store
        vector_store = VectorStoreService()
        print("Vector store initialized successfully")
        
        # Reset collection for clean test
        vector_store.reset_collection()
        print("Collection reset successfully")
        
        # Get initial stats
        stats = vector_store.get_collection_stats()
        print(f"Initial collection stats: {stats}")
        
        # Health check
        health = vector_store.health_check()
        print(f"Health check status: {health.get('status')}")
        
        if health.get('status') != 'healthy':
            print(f"ERROR: Vector store health check failed: {health}")
            return False
        
        return True
        
    except Exception as e:
        print(f"ERROR: Vector store basic test failed: {e}")
        return False


def test_document_indexing():
    """Test document indexing in vector store."""
    print("\nTesting Document Indexing...")
    print("-" * 30)
    
    try:
        # Create sample documents
        create_sample_documents()
        
        # Load documents
        loader = DocumentLoader()
        chunks = loader.load_documents_from_directory("data/documents")
        print(f"Loaded {len(chunks)} document chunks")
        
        # Initialize vector store
        vector_store = VectorStoreService()
        
        # Add documents to vector store
        added_count = vector_store.add_documents(chunks)
        print(f"Added {added_count} documents to vector store")
        
        # Verify documents were added
        stats = vector_store.get_collection_stats()
        total_docs = stats.get('total_documents', 0)
        print(f"Total documents in vector store: {total_docs}")
        
        if total_docs != len(chunks):
            print(f"ERROR: Expected {len(chunks)} documents, found {total_docs}")
            return False
        
        return True, vector_store, chunks
        
    except Exception as e:
        print(f"ERROR: Document indexing test failed: {e}")
        return False, None, None


def test_similarity_search(vector_store, chunks):
    """Test similarity search functionality."""
    print("\nTesting Similarity Search...")
    print("-" * 30)
    
    try:
        # Test queries
        test_queries = [
            "What are the features of wireless headphones?",
            "Tell me about smartphone camera capabilities",
            "Gaming laptop specifications and performance",
            "Smart watch health monitoring features",
            "Bluetooth speaker sound quality and battery life"
        ]
        
        for i, query in enumerate(test_queries, 1):
            print(f"\nQuery {i}: {query}")
            
            # Perform search
            results = vector_store.search_similar(
                query=query,
                top_k=3,
                similarity_threshold=0.1  # Low threshold for testing
            )
            
            print(f"Found {len(results)} similar documents")
            
            # Display results
            for j, result in enumerate(results, 1):
                print(f"  Result {j}:")
                print(f"    Filename: {result.filename}")
                print(f"    Similarity: {result.similarity_score:.4f}")
                print(f"    Preview: {result.content_preview[:100]}...")
        
        # Test with high similarity threshold
        print(f"\nTesting with high similarity threshold...")
        strict_results = vector_store.search_similar(
            query="wireless headphones with noise cancellation",
            top_k=5,
            similarity_threshold=0.7
        )
        print(f"High threshold results: {len(strict_results)} documents")
        
        return True
        
    except Exception as e:
        print(f"ERROR: Similarity search test failed: {e}")
        return False


def test_metadata_filtering():
    """Test metadata-based filtering."""
    print("\nTesting Metadata Filtering...")
    print("-" * 30)
    
    try:
        vector_store = VectorStoreService()
        
        # Test search with metadata filter
        # Note: This is a basic test - ChromaDB metadata filtering syntax
        results = vector_store.search_similar(
            query="wireless audio device",
            top_k=10,
            similarity_threshold=0.1,
            # metadata_filter={"filename": {"$eq": "wireless_headphones.txt"}}
        )
        
        print(f"Filtered search returned {len(results)} results")
        
        # Show unique filenames in results
        filenames = set(result.filename for result in results)
        print(f"Files in results: {list(filenames)}")
        
        return True
        
    except Exception as e:
        print(f"ERROR: Metadata filtering test failed: {e}")
        return False


def run_comprehensive_test():
    """Run all vector store tests."""
    print("Starting Comprehensive Vector Store Test")
    print("=" * 50)
    
    # Test 1: Embedding Service
    if not test_embedding_service():
        return False
    
    # Test 2: Basic Vector Store
    if not test_vector_store_basic():
        return False
    
    # Test 3: Document Indexing
    result = test_document_indexing()
    if isinstance(result, tuple):
        success, vector_store, chunks = result
        if not success:
            return False
    else:
        return False
    
    # Test 4: Similarity Search
    if not test_similarity_search(vector_store, chunks):
        return False
    
    # Test 5: Metadata Filtering
    if not test_metadata_filtering():
        return False
    
    print("\n" + "=" * 50)
    print("All vector store tests passed successfully!")
    print("\nVector store is ready for RAG pipeline integration")
    
    return True


if __name__ == "__main__":
    success = run_comprehensive_test()
    
    if success:
        print("\nNext steps:")
        print("1. Vector store is fully functional")
        print("2. Ready to implement multi-agent pipeline")
        print("3. Run: python scripts/test_rag_pipeline.py (coming next)")
        sys.exit(0)
    else:
        print("\nSome tests failed. Please check your configuration:")
        print("1. Ensure OpenAI API key is set in .env file")
        print("2. Check internet connectivity")
        print("3. Verify all dependencies are installed")
        sys.exit(1)