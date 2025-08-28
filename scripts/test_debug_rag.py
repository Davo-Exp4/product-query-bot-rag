#!/usr/bin/env python3
"""
Debug script for RAG pipeline issues.
This will help us identify what's going wrong step by step.
"""

import sys
import os
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.rag_pipeline import RAGPipeline
from src.models.schemas import QueryRequest
from src.utils.document_loader import DocumentLoader, create_sample_documents
from src.services.vector_store import VectorStoreService
from src.agents.retriever_agent import RetrieverAgent
from src.agents.responder_agent import ResponderAgent


def debug_vector_store():
    """Debug vector store search functionality."""
    print("DEBUGGING VECTOR STORE")
    print("=" * 40)
    
    try:
        # Setup vector store
        create_sample_documents()
        loader = DocumentLoader()
        chunks = loader.load_documents_from_directory("data/documents")
        
        vector_store = VectorStoreService()
        vector_store.reset_collection()
        vector_store.add_documents(chunks)
        
        print(f"Vector store indexed {len(chunks)} chunks")
        
        # Test direct search
        test_query = "wireless headphones features"
        print(f"\nTesting direct search: '{test_query}'")
        
        results = vector_store.search_similar(
            query=test_query,
            top_k=5,
            similarity_threshold=0.1  # Very low threshold
        )
        
        print(f"Found {len(results)} results")
        for i, result in enumerate(results):
            print(f"  {i+1}. {result.filename} (score: {result.similarity_score:.4f})")
            print(f"     Preview: {result.content_preview[:100]}...")
        
        return len(results) > 0
        
    except Exception as e:
        print(f"ERROR in vector store: {e}")
        return False


def debug_retriever_agent():
    """Debug retriever agent functionality."""
    print("\nDEBUGGING RETRIEVER AGENT")
    print("=" * 40)
    
    try:
        # Setup
        vector_store = VectorStoreService()
        retriever = RetrieverAgent(vector_store)
        
        # Test query processing
        from src.models.schemas import AgentContext
        context = AgentContext(
            user_id="debug_user",
            query="What are the features of wireless headphones?"
        )
        
        print(f"Processing query: '{context.query}'")
        
        # Process with retriever
        result_context = retriever.process(context)
        
        print(f"Retrieved documents: {len(result_context.retrieved_documents)}")
        
        for i, doc in enumerate(result_context.retrieved_documents):
            print(f"  {i+1}. {doc.filename} (score: {doc.similarity_score:.4f})")
        
        # Check metadata
        metadata = result_context.processing_metadata.get("retriever_agent", {})
        print(f"Processing time: {metadata.get('processing_time', 'unknown')}s")
        print(f"Query analysis: {metadata.get('query_analysis', {}).get('query_type', 'unknown')}")
        
        return len(result_context.retrieved_documents) > 0
        
    except Exception as e:
        print(f"ERROR in retriever agent: {e}")
        import traceback
        traceback.print_exc()
        return False


def debug_responder_agent():
    """Debug responder agent with mock data."""
    print("\nDEBUGGING RESPONDER AGENT")
    print("=" * 40)
    
    try:
        # Create mock context with documents
        from src.models.schemas import AgentContext, DocumentSource
        
        mock_docs = [
            DocumentSource(
                id="test_doc",
                filename="test.txt",
                content_preview="This is a test document about wireless headphones with great sound quality.",
                similarity_score=0.85,
                chunk_index=0
            )
        ]
        
        context = AgentContext(
            user_id="debug_user",
            query="What are the features of wireless headphones?"
        )
        context.retrieved_documents = mock_docs
        context.processing_metadata["retriever_agent"] = {
            "query_analysis": {"query_type": "specification"}
        }
        
        # Test responder
        responder = ResponderAgent()
        print("Testing responder agent with mock data...")
        
        result_context = responder.process(context)
        
        final_response = result_context.processing_metadata.get("final_response")
        print(f"Generated response: {final_response[:200] if final_response else 'None'}...")
        
        return final_response is not None
        
    except Exception as e:
        print(f"ERROR in responder agent: {e}")
        import traceback
        traceback.print_exc()
        return False


def debug_simple_query():
    """Test a very simple end-to-end query."""
    print("\nDEBUGGING SIMPLE QUERY")
    print("=" * 40)
    
    try:
        # Setup complete system
        create_sample_documents()
        loader = DocumentLoader()
        chunks = loader.load_documents_from_directory("data/documents")
        
        vector_store = VectorStoreService()
        vector_store.reset_collection()
        vector_store.add_documents(chunks)
        
        rag_pipeline = RAGPipeline(vector_store=vector_store)
        
        # Simple test query
        request = QueryRequest(
            user_id="simple_test",
            query="headphones",  # Very simple query
            include_sources=True
        )
        
        print(f"Testing simple query: '{request.query}'")
        
        response = rag_pipeline.process_query(request)
        
        print(f"Response status: {response.status}")
        print(f"Response length: {len(response.response)} characters")
        print(f"Sources: {len(response.sources)}")
        print(f"Processing time: {response.processing_time:.3f}s")
        print(f"Response preview: {response.response[:200]}...")
        
        return response.status.value == "completed"
        
    except Exception as e:
        print(f"ERROR in simple query: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all debug tests."""
    print("RAG PIPELINE DEBUG SESSION")
    print("=" * 50)
    
    results = {
        "vector_store": debug_vector_store(),
        "retriever_agent": debug_retriever_agent(),
        "responder_agent": debug_responder_agent(),
        "simple_query": debug_simple_query()
    }
    
    print("\n" + "=" * 50)
    print("DEBUG RESULTS:")
    for component, success in results.items():
        status = "PASS" if success else "FAIL"
        print(f"  {component}: {status}")
    
    if all(results.values()):
        print("\nAll components working! The main test should work now.")
    else:
        print("\nSome components have issues. Check the error messages above.")
    
    return all(results.values())


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)