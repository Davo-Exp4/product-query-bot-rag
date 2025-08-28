"""
RAG Pipeline orchestrating multi-agent workflow using LangGraph.

This module implements the core RAG pipeline that coordinates:
1. Query validation and preprocessing
2. Retriever agent for document search
3. Responder agent for response generation
4. Result compilation and quality assurance
"""

import logging
from typing import Dict, Any, Optional, TypedDict
from datetime import datetime

from langgraph.graph import StateGraph, END
from langchain_core.runnables import RunnableConfig

from src.models.schemas import QueryRequest, QueryResponse, AgentContext, QueryStatus
from src.agents.retriever_agent import RetrieverAgent
from src.agents.responder_agent import ResponderAgent
from src.services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


class RAGState(TypedDict):
    """
    State structure for the RAG pipeline graph.
    
    This defines the data structure that flows through the LangGraph workflow.
    """
    # Input data
    user_id: str
    query: str
    
    # Agent context
    agent_context: Optional[AgentContext]
    
    # Processing metadata
    pipeline_metadata: Dict[str, Any]
    
    # Output data
    response: Optional[str]
    status: str
    error: Optional[str]


class RAGPipeline:
    """
    Multi-agent RAG pipeline using LangGraph for workflow orchestration.
    
    This pipeline implements a sophisticated RAG system with:
    - Stateful workflow management
    - Agent coordination and communication
    - Error handling and recovery
    - Performance monitoring and logging
    """
    
    def __init__(
        self,
        vector_store: VectorStoreService = None,
        retriever_agent: RetrieverAgent = None,
        responder_agent: ResponderAgent = None
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            vector_store: Vector store service for document retrieval
            retriever_agent: Agent for document retrieval
            responder_agent: Agent for response generation
        """
        # Initialize components
        self.vector_store = vector_store or VectorStoreService()
        self.retriever_agent = retriever_agent or RetrieverAgent(self.vector_store)
        self.responder_agent = responder_agent or ResponderAgent()
        
        # Pipeline metadata
        self.pipeline_name = "RAGPipeline"
        self.version = "1.0.0"
        
        # Build the LangGraph workflow
        self.workflow = self._build_workflow()
        
        logger.info(f"Initialized {self.pipeline_name} v{self.version}")
    
    def _build_workflow(self) -> StateGraph:
        """
        Build the LangGraph workflow for the RAG pipeline.
        
        Returns:
            Compiled LangGraph workflow
        """
        logger.debug("Building LangGraph workflow")
        
        # Create the state graph
        workflow = StateGraph(RAGState)
        
        # Add nodes (each represents a step in the pipeline)
        workflow.add_node("validate_input", self._validate_input_node)
        workflow.add_node("retrieve_documents", self._retrieve_documents_node)
        workflow.add_node("generate_response", self._generate_response_node)
        workflow.add_node("finalize_result", self._finalize_result_node)
        workflow.add_node("handle_error", self._handle_error_node)
        
        # Set entry point
        workflow.set_entry_point("validate_input")
        
        # Add edges (define the flow between nodes)
        workflow.add_edge("validate_input", "retrieve_documents")
        workflow.add_edge("retrieve_documents", "generate_response")
        workflow.add_edge("generate_response", "finalize_result")
        workflow.add_edge("finalize_result", END)
        workflow.add_edge("handle_error", END)
        
        # Add conditional edges for error handling
        workflow.add_conditional_edges(
            "validate_input",
            self._should_continue_after_validation,
            {
                "continue": "retrieve_documents",
                "error": "handle_error"
            }
        )
        
        workflow.add_conditional_edges(
            "retrieve_documents",
            self._should_continue_after_retrieval,
            {
                "continue": "generate_response",
                "error": "handle_error"
            }
        )
        
        workflow.add_conditional_edges(
            "generate_response",
            self._should_continue_after_generation,
            {
                "continue": "finalize_result",
                "error": "handle_error"
            }
        )
        
        # Compile the workflow
        compiled_workflow = workflow.compile()
        logger.debug("LangGraph workflow compiled successfully")
        
        return compiled_workflow
    
    def process_query(self, request: QueryRequest) -> QueryResponse:
        """
        Process a user query through the complete RAG pipeline.
        
        Args:
            request: Query request with user ID and query text
            
        Returns:
            Complete query response with generated answer
        """
        start_time = datetime.utcnow()
        
        logger.info(f"Processing query for user {request.user_id}: '{request.query[:50]}...'")
        
        try:
            # Initialize pipeline state
            initial_state: RAGState = {
                "user_id": request.user_id,
                "query": request.query,
                "agent_context": None,
                "pipeline_metadata": {
                    "start_time": start_time.isoformat(),
                    "pipeline_version": self.version,
                    "request_params": {
                        "top_k": request.top_k,
                        "include_sources": request.include_sources
                    }
                },
                "response": None,
                "status": "processing",
                "error": None
            }
            
            # Execute the workflow
            config = RunnableConfig(
                configurable={
                    "thread_id": f"user_{request.user_id}_{int(start_time.timestamp())}"
                }
            )
            
            final_state = self.workflow.invoke(initial_state, config=config)
            
            # Calculate processing time
            end_time = datetime.utcnow()
            processing_time = (end_time - start_time).total_seconds()
            
            # Build response
            agent_context = final_state.get("agent_context")
            final_response = final_state.get("response", "I apologize, but I couldn't generate a response.")
            
            # Get retrieved documents if they exist and sources are requested
            retrieved_docs = []
            if request.include_sources and agent_context and hasattr(agent_context, 'retrieved_documents'):
                retrieved_docs = agent_context.retrieved_documents
            
            response = QueryResponse(
                user_id=request.user_id,
                query=request.query,
                response=final_response,
                sources=retrieved_docs,
                processing_time=processing_time,
                status=QueryStatus(final_state.get("status", "failed")),
                metadata=final_state.get("pipeline_metadata", {})
            )
            
            logger.info(f"Query processed successfully in {processing_time:.3f}s")
            return response
            
        except Exception as e:
            processing_time = (datetime.utcnow() - start_time).total_seconds()
            logger.error(f"Pipeline failed: {e}")
            
            # Return error response
            return QueryResponse(
                user_id=request.user_id,
                query=request.query,
                response=f"I encountered an error while processing your query. Please try again.",
                sources=[],
                processing_time=processing_time,
                status=QueryStatus.FAILED,
                metadata={
                    "error": str(e),
                    "pipeline_version": self.version
                }
            )
    
    # Workflow node implementations
    
    def _validate_input_node(self, state: RAGState) -> RAGState:
        """Validate input and initialize agent context."""
        logger.debug("Executing validate_input node")
        
        try:
            # Create agent context
            agent_context = AgentContext(
                user_id=state["user_id"],
                query=state["query"]
            )
            
            state["agent_context"] = agent_context
            state["status"] = "validated"
            
            logger.debug("Input validation successful")
            
        except Exception as e:
            logger.error(f"Input validation failed: {e}")
            state["error"] = f"Input validation failed: {str(e)}"
            state["status"] = "failed"
        
        return state
    
    def _retrieve_documents_node(self, state: RAGState) -> RAGState:
        """Execute document retrieval using the retriever agent."""
        logger.debug("Executing retrieve_documents node")
        
        try:
            agent_context = state["agent_context"]
            
            # Execute retriever agent
            updated_context = self.retriever_agent.process(agent_context)
            
            state["agent_context"] = updated_context
            state["status"] = "documents_retrieved"
            
            doc_count = len(updated_context.retrieved_documents)
            logger.debug(f"Document retrieval successful: {doc_count} documents")
            
        except Exception as e:
            logger.error(f"Document retrieval failed: {e}")
            state["error"] = f"Document retrieval failed: {str(e)}"
            state["status"] = "failed"
        
        return state
    
    def _generate_response_node(self, state: RAGState) -> RAGState:
        """Generate response using the responder agent."""
        logger.debug("Executing generate_response node")
        
        try:
            agent_context = state["agent_context"]
            
            # Execute responder agent
            updated_context = self.responder_agent.process(agent_context)
            
            state["agent_context"] = updated_context
            state["response"] = updated_context.processing_metadata.get("final_response")
            state["status"] = "response_generated"
            
            response_length = len(state["response"]) if state["response"] else 0
            logger.debug(f"Response generation successful: {response_length} characters")
            
        except Exception as e:
            logger.error(f"Response generation failed: {e}")
            state["error"] = f"Response generation failed: {str(e)}"
            state["status"] = "failed"
        
        return state
    
    def _finalize_result_node(self, state: RAGState) -> RAGState:
        """Finalize the pipeline result with metadata."""
        logger.debug("Executing finalize_result node")
        
        try:
            # Add final metadata
            agent_context = state["agent_context"]
            state["pipeline_metadata"].update({
                "agents_executed": ["RetrieverAgent", "ResponderAgent"],
                "documents_used": len(agent_context.retrieved_documents) if agent_context else 0,
                "agent_metadata": agent_context.processing_metadata if agent_context else {},
                "completion_time": datetime.utcnow().isoformat()
            })
            
            state["status"] = "completed"
            logger.debug("Pipeline finalization successful")
            
        except Exception as e:
            logger.error(f"Pipeline finalization failed: {e}")
            state["error"] = f"Pipeline finalization failed: {str(e)}"
            state["status"] = "failed"
        
        return state
    
    def _handle_error_node(self, state: RAGState) -> RAGState:
        """Handle errors and provide fallback response."""
        logger.debug("Executing handle_error node")
        
        error_message = state.get("error", "Unknown error occurred")
        
        # Provide user-friendly fallback response
        state["response"] = ("I apologize, but I'm having trouble processing your request right now. "
                           "Please try rephrasing your question or contact support if the issue persists.")
        
        state["pipeline_metadata"]["error_handled"] = True
        state["pipeline_metadata"]["original_error"] = error_message
        state["status"] = "failed_with_fallback"
        
        logger.info(f"Error handled with fallback response: {error_message}")
        return state
    
    # Conditional edge functions
    
    def _should_continue_after_validation(self, state: RAGState) -> str:
        """Determine if pipeline should continue after validation."""
        return "error" if state.get("error") else "continue"
    
    def _should_continue_after_retrieval(self, state: RAGState) -> str:
        """Determine if pipeline should continue after retrieval."""
        return "error" if state.get("error") else "continue"
    
    def _should_continue_after_generation(self, state: RAGState) -> str:
        """Determine if pipeline should continue after generation."""
        return "error" if state.get("error") else "continue"
    
    # Utility methods
    
    def get_pipeline_info(self) -> Dict[str, Any]:
        """
        Get information about the RAG pipeline.
        
        Returns:
            Dictionary with pipeline metadata and agent information
        """
        return {
            "pipeline_name": self.pipeline_name,
            "version": self.version,
            "workflow_nodes": ["validate_input", "retrieve_documents", "generate_response", "finalize_result"],
            "agents": {
                "retriever": self.retriever_agent.get_agent_info(),
                "responder": self.responder_agent.get_agent_info()
            },
            "vector_store": self.vector_store.get_collection_stats(),
            "capabilities": [
                "multi_agent_coordination",
                "stateful_workflow_management", 
                "error_handling_and_recovery",
                "source_attribution",
                "performance_monitoring"
            ]
        }
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform comprehensive health check of the entire pipeline.
        
        Returns:
            Health status for all components
        """
        try:
            # Check individual components
            vector_store_health = self.vector_store.health_check()
            retriever_health = self.retriever_agent.health_check()
            responder_health = self.responder_agent.health_check()
            
            # Overall health determination
            all_healthy = all([
                vector_store_health.get("status") == "healthy",
                retriever_health.get("status") == "healthy", 
                responder_health.get("status") == "healthy"
            ])
            
            health_status = {
                "pipeline_name": self.pipeline_name,
                "overall_status": "healthy" if all_healthy else "unhealthy",
                "components": {
                    "vector_store": vector_store_health,
                    "retriever_agent": retriever_health,
                    "responder_agent": responder_health
                },
                "workflow_status": "operational",
                "last_check": datetime.utcnow().isoformat()
            }
            
            logger.info(f"Pipeline health check: {health_status['overall_status']}")
            return health_status
            
        except Exception as e:
            logger.error(f"Pipeline health check failed: {e}")
            return {
                "pipeline_name": self.pipeline_name,
                "overall_status": "unhealthy",
                "error": str(e),
                "last_check": datetime.utcnow().isoformat()
            }