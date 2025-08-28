#!/usr/bin/env python3
"""
Comprehensive test for the complete RAG pipeline.
This tests the integration of all components: document loading, vector store, 
retriever agent, responder agent, and LangGraph orchestration.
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


def setup_rag_system():
    """
    Set up the complete RAG system with sample documents.
    
    Returns:
        Tuple of (RAGPipeline, success_status)
    """
    print("Setting up RAG system...")
    print("-" * 40)
    
    try:
        # Step 1: Create sample documents
        print("1. Creating sample documents...")
        create_sample_documents()
        print("   Sample documents created")
        
        # Step 2: Load documents
        print("2. Loading and processing documents...")
        loader = DocumentLoader()
        chunks = loader.load_documents_from_directory("data/documents")
        print(f"   Loaded {len(chunks)} document chunks")
        
        # Step 3: Initialize vector store and index documents
        print("3. Initializing vector store...")
        vector_store = VectorStoreService()
        vector_store.reset_collection()  # Clean slate for testing
        
        added_count = vector_store.add_documents(chunks)
        print(f"   Indexed {added_count} documents in vector store")
        
        # Step 4: Initialize RAG pipeline
        print("4. Initializing RAG pipeline...")
        rag_pipeline = RAGPipeline(vector_store=vector_store)
        print("   RAG pipeline initialized")
        
        # Step 5: Health check
        print("5. Performing system health check...")
        health = rag_pipeline.health_check()
        overall_status = health.get("overall_status")
        print(f"   System health: {overall_status}")
        
        if overall_status != "healthy":
            print("   ERROR: System health check failed")
            print(f"   Health details: {health}")
            return None, False
        
        print("   RAG system setup completed successfully!")
        return rag_pipeline, True
        
    except Exception as e:
        print(f"   ERROR: RAG system setup failed: {e}")
        return None, False


def test_rag_queries(rag_pipeline):
    """
    Test the RAG pipeline with various types of queries.
    
    Args:
        rag_pipeline: Initialized RAG pipeline
        
    Returns:
        Boolean indicating test success
    """
    print("\nTesting RAG Pipeline Queries...")
    print("-" * 40)
    
    # Test queries covering different scenarios
    test_queries = [
        {
            "query": "What are the key features of wireless headphones?",
            "user_id": "test_user_1",
            "expected_keywords": ["noise", "cancell", "battery", "bluetooth"],
            "description": "Feature inquiry"
        },
        {
            "query": "Tell me about smartphone camera specifications",
            "user_id": "test_user_2", 
            "expected_keywords": ["camera", "MP", "lens", "photo"],
            "description": "Specification query"
        },
        {
            "query": "What gaming laptop has the best performance?",
            "user_id": "test_user_3",
            "expected_keywords": ["gaming", "performance", "processor", "graphics"],
            "description": "Performance comparison"
        },
        {
            "query": "How much does the smart watch cost?",
            "user_id": "test_user_4",
            "expected_keywords": ["price", "$", "cost", "watch"],
            "description": "Pricing inquiry"
        },
        {
            "query": "Which Bluetooth speaker has the longest battery life?",
            "user_id": "test_user_5",
            "expected_keywords": ["battery", "hours", "speaker", "bluetooth"],
            "description": "Battery comparison"
        }
    ]
    
    successful_queries = 0
    
    for i, test_case in enumerate(test_queries, 1):
        print(f"\nQuery {i}: {test_case['description']}")
        print(f"Question: {test_case['query']}")
        
        try:
            # Create query request
            request = QueryRequest(
                user_id=test_case['user_id'],
                query=test_case['query'],
                include_sources=True
            )
            
            # Process query through RAG pipeline
            response = rag_pipeline.process_query(request)
            
            # Analyze response
            success = analyze_response(response, test_case)
            if success:
                successful_queries += 1
                print("   Status: PASSED")
            else:
                print("   Status: FAILED")
            
            # Display response details
            print(f"   Processing time: {response.processing_time:.3f}s")
            print(f"   Sources used: {len(response.sources)}")
            print(f"   Response length: {len(response.response)} characters")
            print(f"   Response preview: {response.response[:150]}...")
            
        except Exception as e:
            print(f"   ERROR: Query failed: {e}")
            print("   Status: FAILED")
    
    success_rate = successful_queries / len(test_queries)
    print(f"\n" + "=" * 50)
    print(f"Query Test Results: {successful_queries}/{len(test_queries)} passed ({success_rate*100:.1f}%)")
    
    return success_rate >= 0.8  # 80% success rate required


def analyze_response(response, test_case):
    """
    Analyze if a response meets quality expectations.
    
    Args:
        response: QueryResponse object
        test_case: Test case with expected keywords
        
    Returns:
        Boolean indicating if response passed analysis
    """
    # Check basic response validity
    if not response.response or len(response.response.strip()) < 50:
        return False
    
    if response.status.value != "completed":
        return False
    
    # Check for expected keywords (case insensitive)
    response_lower = response.response.lower()
    keyword_matches = sum(1 for keyword in test_case['expected_keywords'] 
                         if keyword.lower() in response_lower)
    
    keyword_score = keyword_matches / len(test_case['expected_keywords'])
    
    # Check if sources were used
    has_sources = len(response.sources) > 0
    
    # Overall quality score
    quality_factors = [
        len(response.response) >= 100,  # Adequate length
        keyword_score >= 0.5,          # Keyword relevance
        has_sources,                   # Source grounding
        response.processing_time < 10.0 # Reasonable processing time
    ]
    
    quality_score = sum(quality_factors) / len(quality_factors)
    return quality_score >= 0.75


def test_edge_cases(rag_pipeline):
    """
    Test edge cases and error handling.
    
    Args:
        rag_pipeline: Initialized RAG pipeline
        
    Returns:
        Boolean indicating test success
    """
    print("\nTesting Edge Cases...")
    print("-" * 30)
    
    edge_cases = [
        {
            "query": "",
            "user_id": "empty_query_user",
            "description": "Empty query"
        },
        {
            "query": "xyz quantum flux capacitor nonexistent product",
            "user_id": "nonsense_user", 
            "description": "Nonsensical query"
        },
        {
            "query": "a",
            "user_id": "short_user",
            "description": "Very short query"
        },
        {
            "query": "Tell me everything about every product you have with full specifications and details " * 20,
            "user_id": "long_user",
            "description": "Extremely long query"
        }
    ]
    
    passed_cases = 0
    
    for i, test_case in enumerate(edge_cases, 1):
        print(f"\nEdge Case {i}: {test_case['description']}")
        
        try:
            request = QueryRequest(
                user_id=test_case['user_id'],
                query=test_case['query']
            )
            
            response = rag_pipeline.process_query(request)
            
            # For edge cases, we mainly check that the system doesn't crash
            # and provides some kind of meaningful response
            if response and response.response and len(response.response.strip()) > 20:
                print("   Status: HANDLED GRACEFULLY")
                passed_cases += 1
            else:
                print("   Status: POOR HANDLING")
            
            print(f"   Response: {response.response[:100]}...")
            
        except Exception as e:
            print(f"   ERROR: {e}")
            print("   Status: SYSTEM ERROR")
    
    success_rate = passed_cases / len(edge_cases)
    print(f"\nEdge Case Results: {passed_cases}/{len(edge_cases)} handled gracefully ({success_rate*100:.1f}%)")
    
    return success_rate >= 0.75


def performance_test(rag_pipeline):
    """
    Test performance characteristics of the RAG pipeline.
    
    Args:
        rag_pipeline: Initialized RAG pipeline
        
    Returns:
        Performance metrics
    """
    print("\nPerformance Testing...")
    print("-" * 30)
    
    import time
    
    # Test query for performance measurement
    test_query = "What are the main features and specifications of the gaming laptop?"
    processing_times = []
    
    print(f"Running performance test with {5} iterations...")
    
    for i in range(5):
        request = QueryRequest(
            user_id=f"perf_user_{i}",
            query=test_query
        )
        
        start_time = time.time()
        response = rag_pipeline.process_query(request)
        end_time = time.time()
        
        processing_time = end_time - start_time
        processing_times.append(processing_time)
        
        print(f"   Iteration {i+1}: {processing_time:.3f}s")
    
    # Calculate performance metrics
    avg_time = sum(processing_times) / len(processing_times)
    min_time = min(processing_times)
    max_time = max(processing_times)
    
    metrics = {
        "average_processing_time": avg_time,
        "min_processing_time": min_time,
        "max_processing_time": max_time,
        "performance_grade": "good" if avg_time < 5.0 else "needs_improvement"
    }
    
    print(f"\nPerformance Metrics:")
    print(f"   Average time: {avg_time:.3f}s")
    print(f"   Min time: {min_time:.3f}s")
    print(f"   Max time: {max_time:.3f}s")
    print(f"   Grade: {metrics['performance_grade']}")
    
    return metrics


def run_comprehensive_test():
    """Run all RAG pipeline tests."""
    print("RAG Pipeline Comprehensive Test")
    print("=" * 50)
    
    # Setup
    rag_pipeline, setup_success = setup_rag_system()
    if not setup_success:
        print("FATAL: RAG system setup failed")
        return False
    
    # Test 1: Basic query functionality
    query_success = test_rag_queries(rag_pipeline)
    
    # Test 2: Edge cases
    edge_case_success = test_edge_cases(rag_pipeline)
    
    # Test 3: Performance
    performance_metrics = performance_test(rag_pipeline)
    performance_success = performance_metrics["performance_grade"] == "good"
    
    # Final assessment
    print("\n" + "=" * 50)
    print("FINAL TEST RESULTS")
    print("=" * 50)
    print(f"System Setup: {'PASSED' if setup_success else 'FAILED'}")
    print(f"Query Processing: {'PASSED' if query_success else 'FAILED'}")
    print(f"Edge Case Handling: {'PASSED' if edge_case_success else 'FAILED'}")
    print(f"Performance: {'PASSED' if performance_success else 'NEEDS IMPROVEMENT'}")
    
    overall_success = all([setup_success, query_success, edge_case_success, performance_success])
    
    print(f"\nOVERALL RESULT: {'PASSED' if overall_success else 'FAILED'}")
    
    if overall_success:
        print("\nCongratulations! Your RAG pipeline is production-ready!")
        print("\nNext steps:")
        print("1. RAG pipeline is fully functional")
        print("2. Ready to implement FastAPI endpoints")
        print("3. Ready for Docker containerization")
        print("4. Ready for deployment and scaling")
    else:
        print("\nSome components need attention before production deployment.")
        print("Review the test results above and address any failing components.")
    
    return overall_success


if __name__ == "__main__":
    success = run_comprehensive_test()
    
    if success:
        print("\n" + "="*50)
        print("RAG PIPELINE TEST: SUCCESS")
        print("Your multi-agent RAG system is ready for production!")
        sys.exit(0)
    else:
        print("\n" + "="*50)
        print("RAG PIPELINE TEST: NEEDS WORK") 
        print("Please review and fix the issues identified above.")
        sys.exit(1)