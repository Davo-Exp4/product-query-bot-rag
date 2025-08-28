#!/usr/bin/env python3
"""
Test script for FastAPI integration.
This tests the complete API functionality including all endpoints.
"""

import sys
import json
import time
import requests
from pathlib import Path
from typing import Dict, Any

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.document_loader import create_sample_documents
from src.services.vector_store import VectorStoreService


def setup_test_data():
    """Set up test data for API testing."""
    print("Setting up test data...")
    
    try:
        # Create sample documents
        create_sample_documents()
        
        # Initialize and populate vector store
        vector_store = VectorStoreService()
        from src.utils.document_loader import DocumentLoader
        
        loader = DocumentLoader()
        chunks = loader.load_documents_from_directory("data/documents")
        
        vector_store.reset_collection()
        vector_store.add_documents(chunks)
        
        print(f"Test data setup complete: {len(chunks)} documents indexed")
        return True
        
    except Exception as e:
        print(f"Failed to setup test data: {e}")
        return False


def test_api_health_checks(base_url: str):
    """Test health check endpoints."""
    print("\nTesting Health Check Endpoints...")
    print("-" * 40)
    
    endpoints = [
        "/",
        "/health", 
        "/info"
    ]
    
    results = {}
    
    for endpoint in endpoints:
        try:
            response = requests.get(f"{base_url}{endpoint}", timeout=10)
            
            results[endpoint] = {
                "status_code": response.status_code,
                "success": response.status_code == 200,
                "response_time": response.elapsed.total_seconds(),
                "content_length": len(response.content)
            }
            
            if response.status_code == 200:
                print(f"  {endpoint}: PASS ({response.elapsed.total_seconds():.3f}s)")
            else:
                print(f"  {endpoint}: FAIL (status: {response.status_code})")
                
        except Exception as e:
            results[endpoint] = {
                "status_code": None,
                "success": False,
                "error": str(e)
            }
            print(f"  {endpoint}: ERROR - {e}")
    
    success_rate = sum(1 for r in results.values() if r.get("success", False)) / len(results)
    print(f"\nHealth checks: {int(success_rate * 100)}% success rate")
    
    return success_rate >= 0.8


def test_query_endpoint(base_url: str):
    """Test the main query processing endpoint."""
    print("\nTesting Query Processing Endpoint...")
    print("-" * 40)
    
    test_queries = [
        {
            "user_id": "test_user_1",
            "query": "What are the features of wireless headphones?",
            "description": "Feature inquiry"
        },
        {
            "user_id": "test_user_2", 
            "query": "Tell me about smartphone cameras",
            "description": "Product specification"
        },
        {
            "user_id": "test_user_3",
            "query": "Which gaming laptop is best?",
            "description": "Comparison query"
        }
    ]
    
    successful_queries = 0
    
    for i, test_case in enumerate(test_queries, 1):
        print(f"\nQuery {i}: {test_case['description']}")
        print(f"Question: {test_case['query']}")
        
        try:
            response = requests.post(
                f"{base_url}/api/v1/query",
                json=test_case,
                timeout=30
            )
            
            if response.status_code == 200:
                data = response.json()
                print(f"  Status: PASS")
                print(f"  Processing time: {data.get('processing_time', 'unknown'):.3f}s")
                print(f"  Response length: {len(data.get('response', ''))} chars")
                print(f"  Sources: {len(data.get('sources', []))}")
                print(f"  Preview: {data.get('response', '')[:100]}...")
                successful_queries += 1
            else:
                print(f"  Status: FAIL (HTTP {response.status_code})")
                print(f"  Error: {response.text}")
                
        except Exception as e:
            print(f"  Status: ERROR - {e}")
    
    success_rate = successful_queries / len(test_queries)
    print(f"\nQuery tests: {successful_queries}/{len(test_queries)} passed ({success_rate*100:.1f}%)")
    
    return success_rate >= 0.8


def test_system_endpoints(base_url: str):
    """Test system information and monitoring endpoints."""
    print("\nTesting System Endpoints...")
    print("-" * 30)
    
    endpoints = [
        "/api/v1/queries/examples",
        "/api/v1/documents/stats", 
        "/api/v1/pipeline/health",
        "/api/v1/pipeline/info"
    ]
    
    successful_tests = 0
    
    for endpoint in endpoints:
        try:
            response = requests.get(f"{base_url}{endpoint}", timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                print(f"  {endpoint}: PASS")
                
                # Basic validation of response structure
                if "examples" in endpoint and isinstance(data, dict):
                    print(f"    Categories: {len(data)} query categories")
                elif "stats" in endpoint and "collection_stats" in data:
                    print(f"    Documents: {data['collection_stats'].get('total_documents', 0)}")
                elif "health" in endpoint and "pipeline_health" in data:
                    status = data["pipeline_health"].get("overall_status", "unknown")
                    print(f"    Health: {status}")
                elif "info" in endpoint and "pipeline_info" in data:
                    print(f"    Pipeline: {data['pipeline_info'].get('pipeline_name', 'unknown')}")
                    
                successful_tests += 1
            else:
                print(f"  {endpoint}: FAIL (HTTP {response.status_code})")
                
        except Exception as e:
            print(f"  {endpoint}: ERROR - {e}")
    
    success_rate = successful_tests / len(endpoints)
    print(f"\nSystem endpoints: {successful_tests}/{len(endpoints)} passed ({success_rate*100:.1f}%)")
    
    return success_rate >= 0.8


def test_search_endpoint(base_url: str):
    """Test direct document search endpoint."""
    print("\nTesting Direct Search Endpoint...")
    print("-" * 30)
    
    search_tests = [
        {
            "query": "wireless headphones",
            "top_k": 3,
            "threshold": 0.1
        },
        {
            "query": "smartphone camera",
            "top_k": 2,
            "threshold": 0.2
        }
    ]
    
    successful_searches = 0
    
    for i, test_case in enumerate(search_tests, 1):
        try:
            response = requests.post(
                f"{base_url}/api/v1/documents/search",
                json=test_case,
                timeout=15
            )
            
            if response.status_code == 200:
                data = response.json()
                results_count = data.get("total_results", 0)
                search_time = data.get("search_time", 0)
                
                print(f"  Search {i}: PASS")
                print(f"    Results: {results_count}")
                print(f"    Search time: {search_time:.3f}s")
                
                successful_searches += 1
            else:
                print(f"  Search {i}: FAIL (HTTP {response.status_code})")
                
        except Exception as e:
            print(f"  Search {i}: ERROR - {e}")
    
    success_rate = successful_searches / len(search_tests)
    print(f"\nSearch tests: {successful_searches}/{len(search_tests)} passed ({success_rate*100:.1f}%)")
    
    return success_rate >= 0.8


def test_pipeline_test_endpoint(base_url: str):
    """Test the pipeline test endpoint."""
    print("\nTesting Pipeline Test Endpoint...")
    print("-" * 30)
    
    try:
        response = requests.post(
            f"{base_url}/api/v1/pipeline/test",
            json={"test_query": "What products are available?"},
            timeout=20
        )
        
        if response.status_code == 200:
            data = response.json()
            test_status = data.get("test_status", "unknown")
            processing_time = data.get("processing_time", 0)
            
            print(f"  Pipeline test: {test_status.upper()}")
            print(f"  Processing time: {processing_time:.3f}s")
            print(f"  Response preview: {data.get('response_preview', 'None')}")
            
            return test_status == "passed"
        else:
            print(f"  Pipeline test: FAIL (HTTP {response.status_code})")
            return False
            
    except Exception as e:
        print(f"  Pipeline test: ERROR - {e}")
        return False


def test_error_handling(base_url: str):
    """Test error handling and validation."""
    print("\nTesting Error Handling...")
    print("-" * 25)
    
    error_tests = [
        {
            "name": "Empty query",
            "payload": {"user_id": "test", "query": ""},
            "expected_status": 400
        },
        {
            "name": "Missing user_id",
            "payload": {"query": "test query"},
            "expected_status": 422
        },
        {
            "name": "Very long query",
            "payload": {"user_id": "test", "query": "x" * 1001},
            "expected_status": 400
        }
    ]
    
    successful_tests = 0
    
    for test in error_tests:
        try:
            response = requests.post(
                f"{base_url}/api/v1/query",
                json=test["payload"],
                timeout=10
            )
            
            if response.status_code == test["expected_status"]:
                print(f"  {test['name']}: PASS (HTTP {response.status_code})")
                successful_tests += 1
            else:
                print(f"  {test['name']}: FAIL (expected {test['expected_status']}, got {response.status_code})")
                
        except Exception as e:
            print(f"  {test['name']}: ERROR - {e}")
    
    success_rate = successful_tests / len(error_tests)
    print(f"\nError handling: {successful_tests}/{len(error_tests)} passed ({success_rate*100:.1f}%)")
    
    return success_rate >= 0.8


def run_api_tests():
    """Run comprehensive API tests."""
    print("FastAPI Integration Test")
    print("=" * 40)
    
    # Configuration
    base_url = "http://localhost:8000"
    
    print(f"Testing API at: {base_url}")
    print("Make sure the API server is running with: uvicorn src.api.main:app --reload")
    
    # Wait for user confirmation
    input("\nPress Enter when the API server is running...")
    
    # Setup test data
    if not setup_test_data():
        print("FATAL: Failed to setup test data")
        return False
    
    # Wait a moment for the server to initialize with new data
    print("Waiting for server to initialize...")
    time.sleep(3)
    
    # Run test suites
    test_results = {
        "health_checks": test_api_health_checks(base_url),
        "query_processing": test_query_endpoint(base_url),
        "system_endpoints": test_system_endpoints(base_url),
        "document_search": test_search_endpoint(base_url),
        "pipeline_test": test_pipeline_test_endpoint(base_url),
        "error_handling": test_error_handling(base_url)
    }
    
    # Final results
    print("\n" + "=" * 50)
    print("API TEST RESULTS")
    print("=" * 50)
    
    for test_name, passed in test_results.items():
        status = "PASSED" if passed else "FAILED"
        print(f"{test_name:<20}: {status}")
    
    overall_success = all(test_results.values())
    success_rate = sum(test_results.values()) / len(test_results) * 100
    
    print(f"\nOverall Success Rate: {success_rate:.1f}%")
    print(f"Overall Result: {'PASSED' if overall_success else 'FAILED'}")
    
    if overall_success:
        print("\nCongratulations! Your FastAPI integration is production-ready!")
        print("\nNext steps:")
        print("1. API endpoints are fully functional")
        print("2. Ready for Docker containerization") 
        print("3. Ready for deployment and scaling")
    else:
        print("\nSome tests failed. Review the results above.")
        print("Ensure the API server is running and accessible.")
    
    return overall_success


if __name__ == "__main__":
    success = run_api_tests()
    
    if success:
        print("\n" + "="*50)
        print("FASTAPI INTEGRATION TEST: SUCCESS")
        print("Your REST API is ready for production!")
        sys.exit(0)
    else:
        print("\n" + "="*50)
        print("FASTAPI INTEGRATION TEST: NEEDS WORK")
        print("Please review and fix the issues identified above.")
        sys.exit(1)