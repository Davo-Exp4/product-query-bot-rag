#!/usr/bin/env python3
"""
Test script for document loading functionality.
Run this to verify document loading works correctly.
"""

import sys
import os
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.document_loader import DocumentLoader, create_sample_documents


def test_document_loading():
    """Test the complete document loading pipeline."""
    print("Testing Document Loader...")
    print("=" * 50)
    
    # Step 1: Create sample documents
    print("1. Creating sample documents...")
    try:
        create_sample_documents()
        print("   Sample documents created successfully")
    except Exception as e:
        print(f"   Error creating sample documents: {e}")
        return False
    
    # Step 2: Initialize loader
    print("\n2. Initializing document loader...")
    loader = DocumentLoader()
    print("   Document loader initialized")
    
    # Step 3: Load documents
    print("\n3. Loading documents from directory...")
    try:
        chunks = loader.load_documents_from_directory("data/documents")
        print(f"   Successfully loaded {len(chunks)} chunks")
    except Exception as e:
        print(f"   Error loading documents: {e}")
        return False
    
    # Step 4: Analyze chunks
    print("\n4. Analyzing loaded chunks...")
    
    if not chunks:
        print("   No chunks loaded!")
        return False
    
    # Document statistics
    doc_count = len(set(chunk.document_id for chunk in chunks))
    avg_chunk_size = sum(len(chunk.content) for chunk in chunks) / len(chunks)
    
    print(f"   Documents processed: {doc_count}")
    print(f"   Total chunks: {len(chunks)}")
    print(f"   Average chunk size: {avg_chunk_size:.1f} characters")
    
    # Show chunk distribution by document
    print("\n   Chunk distribution by document:")
    chunk_counts = {}
    for chunk in chunks:
        doc_id = chunk.document_id
        chunk_counts[doc_id] = chunk_counts.get(doc_id, 0) + 1
    
    for doc_id, count in sorted(chunk_counts.items()):
        print(f"     {doc_id}: {count} chunks")
    
    # Step 5: Sample chunk analysis
    print("\n5. Sample chunk analysis...")
    sample_chunk = chunks[0]
    
    print(f"   Sample Chunk ID: {sample_chunk.id}")
    print(f"   Document ID: {sample_chunk.document_id}")
    print(f"   Chunk size: {len(sample_chunk.content)} characters")
    print(f"   Metadata keys: {list(sample_chunk.metadata.keys())}")
    
    print("\n   Content preview:")
    preview = sample_chunk.content[:200] + "..." if len(sample_chunk.content) > 200 else sample_chunk.content
    print(f"   {preview}")
    
    # Step 6: Validate chunk quality
    print("\n6. Validating chunk quality...")
    issues = []
    
    for i, chunk in enumerate(chunks[:5]):  # Check first 5 chunks
        if len(chunk.content.strip()) < 50:
            issues.append(f"Chunk {i} too short: {len(chunk.content)} chars")
        if not chunk.content.strip():
            issues.append(f"Chunk {i} is empty")
        if not chunk.metadata.get('source_file'):
            issues.append(f"Chunk {i} missing source file in metadata")
    
    if issues:
        print("   Quality issues found:")
        for issue in issues:
            print(f"     - {issue}")
    else:
        print("   All chunks passed quality checks")
    
    print("\n" + "=" * 50)
    print("Document loading test completed successfully!")
    return True


def test_text_splitter():
    """Test the text splitter specifically."""
    print("\nTesting Text Splitter...")
    print("-" * 30)
    
    from src.utils.document_loader import TextSplitter
    
    # Test with a sample text
    sample_text = """
    This is a sample document for testing the text splitter.
    
    It has multiple paragraphs to test paragraph-level splitting.
    Each paragraph contains several sentences to test sentence-level splitting.
    
    The text splitter should handle different types of content gracefully.
    It should preserve semantic boundaries when possible.
    
    This final paragraph tests edge cases and ensures robust splitting behavior.
    """
    
    splitter = TextSplitter(chunk_size=200, chunk_overlap=50)
    chunks = splitter.split_text(sample_text)
    
    print(f"Original text length: {len(sample_text)} characters")
    print(f"Number of chunks: {len(chunks)}")
    print(f"Average chunk size: {sum(len(c) for c in chunks) / len(chunks):.1f} chars")
    
    print("\nChunks:")
    for i, chunk in enumerate(chunks):
        print(f"  Chunk {i+1} ({len(chunk)} chars): {chunk[:50]}...")
    
    return True


if __name__ == "__main__":
    success = test_document_loading()
    
    if success:
        test_text_splitter()
        print("\nAll tests passed! Document loader is ready for use.")
        sys.exit(0)
    else:
        print("\nSome tests failed. Please check the errors above.")
        sys.exit(1)