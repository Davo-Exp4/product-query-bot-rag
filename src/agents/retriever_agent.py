"""
Retriever Agent for semantic document retrieval in the RAG pipeline.

This agent is responsible for:
1. Query analysis and preprocessing
2. Semantic search in the vector store
3. Result ranking and filtering
4. Context preparation for the responder agent
"""

import logging
from typing import List, Dict, Any, Optional
from datetime import datetime

from src.models.schemas import AgentContext, DocumentSource
from src.services.vector_store import VectorStoreService
from src.core.config import settings

logger = logging.getLogger(__name__)


class QueryAnalyzer:
    """
    Analyzes queries to optimize retrieval strategy.
    
    This component helps the retriever agent understand:
    - Query intent and complexity
    - Optimal search parameters
    - Whether query preprocessing is needed
    """
    
    @staticmethod
    def analyze_query(query: str) -> Dict[str, Any]:
        """
        Analyze query characteristics to optimize retrieval.
        
        Args:
            query: User query string
            
        Returns:
            Dictionary with query analysis results
        """
        analysis = {
            "original_query": query,
            "cleaned_query": query.strip().lower(),
            "word_count": len(query.split()),
            "is_question": query.strip().endswith('?'),
            "query_type": "general",
            "suggested_top_k": settings.rag.top_k_documents,
            "preprocessing_applied": []
        }
        
        # Detect query patterns
        query_lower = query.lower()
        
        # Question patterns
        question_words = ['what', 'how', 'why', 'when', 'where', 'which', 'who']
        if any(word in query_lower for word in question_words):
            analysis["query_type"] = "question"
            analysis["suggested_top_k"] = min(5, settings.rag.top_k_documents + 2)
        
        # Feature/specification queries
        spec_words = ['features', 'specifications', 'specs', 'details', 'characteristics']
        if any(word in query_lower for word in spec_words):
            analysis["query_type"] = "specification"
            analysis["suggested_top_k"] = settings.rag.top_k_documents + 1
        
        # Comparison queries
        comparison_words = ['vs', 'versus', 'compare', 'comparison', 'difference', 'better']
        if any(word in query_lower for word in comparison_words):
            analysis["query_type"] = "comparison"
            analysis["suggested_top_k"] = min(8, settings.rag.top_k_documents * 2)
        
        # Product-specific queries
        product_words = ['price', 'cost', 'buy', 'purchase', 'availability', 'warranty']
        if any(word in query_lower for word in product_words):
            analysis["query_type"] = "product_inquiry"
        
        # Apply preprocessing if needed
        processed_query = analysis["cleaned_query"]
        
        # Remove excessive punctuation but preserve meaning
        import re
        if re.search(r'[!]{2,}|[?]{2,}', processed_query):
            processed_query = re.sub(r'([!?]){2,}', r'\1', processed_query)
            analysis["preprocessing_applied"].append("excessive_punctuation_removed")
        
        analysis["processed_query"] = processed_query
        
        logger.debug(f"Query analysis: {analysis}")
        return analysis


class RetrieverAgent:
    """
    Agent responsible for retrieving relevant documents from the vector store.
    
    This agent implements sophisticated retrieval strategies including:
    - Query analysis and preprocessing
    - Multi-strategy search (semantic + keyword)
    - Result ranking and deduplication
    - Context optimization for downstream agents
    """
    
    def __init__(self, vector_store: VectorStoreService = None):
        """
        Initialize the retriever agent.
        
        Args:
            vector_store: Vector store service for document retrieval
        """
        self.vector_store = vector_store or VectorStoreService()
        self.query_analyzer = QueryAnalyzer()
        
        # Agent metadata
        self.agent_name = "RetrieverAgent"
        self.version = "1.0.0"
        self.capabilities = [
            "semantic_search",
            "query_analysis", 
            "result_ranking",
            "context_optimization"
        ]
        
        logger.info(f"Initialized {self.agent_name} v{self.version}")
    
    def process(self, context: AgentContext) -> AgentContext:
        """
        Main processing method for the retriever agent.
        
        Args:
            context: Current agent context with user query
            
        Returns:
            Updated context with retrieved documents
        """
        logger.info(f"RetrieverAgent processing query for user: {context.user_id}")
        
        start_time = datetime.utcnow()
        
        try:
            # Step 1: Analyze the query
            query_analysis = self.query_analyzer.analyze_query(context.query)
            
            # Step 2: Execute retrieval strategy
            retrieved_documents = self._execute_retrieval(
                query=query_analysis["processed_query"],
                query_analysis=query_analysis,
                context=context
            )
            
            # Step 3: Post-process and rank results
            final_documents = self._post_process_results(
                documents=retrieved_documents,
                query_analysis=query_analysis,
                original_query=context.query
            )
            
            # Step 4: Update context with results
            context.retrieved_documents = final_documents
            
            # Step 5: Add processing metadata
            processing_time = (datetime.utcnow() - start_time).total_seconds()
            context.processing_metadata.update({
                "retriever_agent": {
                    "processing_time": processing_time,
                    "query_analysis": query_analysis,
                    "documents_found": len(final_documents),
                    "retrieval_strategy": "semantic_search",
                    "agent_version": self.version
                }
            })
            
            logger.info(f"RetrieverAgent completed: found {len(final_documents)} documents in {processing_time:.3f}s")
            return context
            
        except Exception as e:
            logger.error(f"RetrieverAgent failed: {e}")
            
            # Add error information to context
            context.processing_metadata["retriever_agent"] = {
                "error": str(e),
                "status": "failed",
                "processing_time": (datetime.utcnow() - start_time).total_seconds()
            }
            
            # Return context with empty results rather than failing completely
            context.retrieved_documents = []
            return context
    
    def _execute_retrieval(
        self, 
        query: str, 
        query_analysis: Dict[str, Any],
        context: AgentContext
    ) -> List[DocumentSource]:
        """
        Execute the retrieval strategy based on query analysis.
        
        Args:
            query: Processed query string
            query_analysis: Analysis results from query analyzer
            context: Agent context for additional parameters
            
        Returns:
            List of retrieved document sources
        """
        logger.debug(f"Executing retrieval for query type: {query_analysis.get('query_type')}")
        
        # Determine search parameters based on analysis
        top_k = query_analysis.get("suggested_top_k", settings.rag.top_k_documents)
        
        # Adjust similarity threshold based on query type
        similarity_threshold = settings.rag.similarity_threshold
        
        if query_analysis.get("query_type") == "specification":
            # Be more permissive for specification queries
            similarity_threshold *= 0.8
        elif query_analysis.get("query_type") == "comparison":
            # Be more strict for comparison queries to avoid irrelevant results
            similarity_threshold *= 1.1
        
        # Execute semantic search
        try:
            documents = self.vector_store.search_similar(
                query=query,
                top_k=top_k,
                similarity_threshold=max(0.1, similarity_threshold)  # Ensure minimum threshold
            )
            
            logger.debug(f"Semantic search returned {len(documents)} documents")
            
            # If no documents found with normal threshold, try with lower threshold
            if not documents and similarity_threshold > 0.1:
                logger.info("No documents found with normal threshold, trying lower threshold")
                documents = self.vector_store.search_similar(
                    query=query,
                    top_k=top_k,
                    similarity_threshold=0.05  # Very permissive for testing
                )
                logger.debug(f"Lower threshold search returned {len(documents)} documents")
            
            return documents
            
        except Exception as e:
            logger.error(f"Retrieval execution failed: {e}")
            raise Exception(f"Document retrieval failed: {str(e)}")
    
    def _post_process_results(
        self,
        documents: List[DocumentSource],
        query_analysis: Dict[str, Any],
        original_query: str
    ) -> List[DocumentSource]:
        """
        Post-process and rank retrieval results.
        
        Args:
            documents: Raw retrieved documents
            query_analysis: Query analysis results
            original_query: Original user query
            
        Returns:
            Processed and ranked documents
        """
        if not documents:
            logger.warning("No documents to post-process")
            return []
        
        logger.debug(f"Post-processing {len(documents)} documents")
        
        # Step 1: Remove duplicates (same document_id)
        seen_docs = set()
        deduplicated = []
        
        for doc in documents:
            if doc.id not in seen_docs:
                deduplicated.append(doc)
                seen_docs.add(doc.id)
        
        if len(deduplicated) != len(documents):
            logger.debug(f"Removed {len(documents) - len(deduplicated)} duplicate documents")
        
        # Step 2: Re-rank based on query type and content relevance
        ranked_documents = self._rank_documents(deduplicated, query_analysis, original_query)
        
        # Step 3: Limit final results
        max_results = min(settings.rag.top_k_documents, len(ranked_documents))
        final_documents = ranked_documents[:max_results]
        
        logger.debug(f"Final document count: {len(final_documents)}")
        return final_documents
    
    def _rank_documents(
        self,
        documents: List[DocumentSource],
        query_analysis: Dict[str, Any],
        original_query: str
    ) -> List[DocumentSource]:
        """
        Rank documents based on relevance and query type.
        
        Args:
            documents: Documents to rank
            query_analysis: Query analysis results
            original_query: Original user query
            
        Returns:
            Ranked documents (best first)
        """
        # For now, we primarily rely on similarity score from vector search
        # In a more advanced system, we could implement additional ranking factors:
        # - Document freshness
        # - Source authority
        # - Content length
        # - Keyword matching
        
        query_type = query_analysis.get("query_type", "general")
        
        def calculate_rank_score(doc: DocumentSource) -> float:
            """Calculate ranking score for a document."""
            base_score = doc.similarity_score
            
            # Apply query-type specific adjustments
            if query_type == "specification" and "specifications" in doc.content_preview.lower():
                base_score *= 1.1
            elif query_type == "product_inquiry" and any(word in doc.content_preview.lower() 
                                                       for word in ["price", "cost", "$"]):
                base_score *= 1.15
            
            return base_score
        
        # Sort by calculated rank score (descending)
        ranked_documents = sorted(
            documents,
            key=calculate_rank_score,
            reverse=True
        )
        
        logger.debug(f"Ranked {len(ranked_documents)} documents by relevance")
        return ranked_documents
    
    def get_agent_info(self) -> Dict[str, Any]:
        """
        Get information about this agent.
        
        Returns:
            Dictionary with agent metadata
        """
        vector_store_stats = self.vector_store.get_collection_stats()
        
        return {
            "agent_name": self.agent_name,
            "version": self.version,
            "capabilities": self.capabilities,
            "vector_store_status": "operational" if vector_store_stats.get("total_documents", 0) > 0 else "empty",
            "indexed_documents": vector_store_stats.get("total_documents", 0),
            "embedding_model": vector_store_stats.get("embedding_model", "unknown"),
            "configuration": {
                "default_top_k": settings.rag.top_k_documents,
                "similarity_threshold": settings.rag.similarity_threshold,
                "supports_query_analysis": True,
                "supports_result_ranking": True
            }
        }
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform health check for the retriever agent.
        
        Returns:
            Health status information
        """
        try:
            # Check vector store health
            vector_health = self.vector_store.health_check()
            
            # Test query analysis
            test_analysis = self.query_analyzer.analyze_query("test query")
            
            health_status = {
                "agent_name": self.agent_name,
                "status": "healthy" if vector_health.get("status") == "healthy" else "unhealthy",
                "vector_store_health": vector_health.get("status", "unknown"),
                "query_analyzer_health": "healthy" if test_analysis else "unhealthy",
                "last_check": datetime.utcnow().isoformat(),
                "capabilities_operational": len(self.capabilities) > 0
            }
            
            return health_status
            
        except Exception as e:
            logger.error(f"RetrieverAgent health check failed: {e}")
            return {
                "agent_name": self.agent_name,
                "status": "unhealthy",
                "error": str(e),
                "last_check": datetime.utcnow().isoformat()
            }