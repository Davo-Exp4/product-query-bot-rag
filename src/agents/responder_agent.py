"""
Responder Agent for generating contextual responses in the RAG pipeline.

This agent is responsible for:
1. Context compilation from retrieved documents
2. Prompt engineering and optimization
3. LLM interaction and response generation
4. Response quality assurance and formatting
"""

import logging
from typing import List, Dict, Any, Optional
from datetime import datetime

from openai import OpenAI
from src.models.schemas import AgentContext, DocumentSource
from src.core.config import settings

logger = logging.getLogger(__name__)


class PromptEngineer:
    """
    Handles prompt construction and optimization for the LLM.
    
    This component creates effective prompts that:
    - Properly contextualize retrieved documents
    - Guide the LLM to provide accurate, helpful responses
    - Minimize hallucination through clear instructions
    - Format responses appropriately for the user
    """
    
    @staticmethod
    def build_context_prompt(
        user_query: str,
        retrieved_documents: List[DocumentSource],
        query_analysis: Dict[str, Any] = None
    ) -> str:
        """
        Build a comprehensive prompt with context from retrieved documents.
        
        Args:
            user_query: Original user question
            retrieved_documents: Documents retrieved by the retriever agent
            query_analysis: Analysis results from query processing
            
        Returns:
            Complete prompt string for the LLM
        """
        # Base system instructions
        system_instruction = """You are a helpful product information assistant. Your job is to answer user questions about products using only the provided context documents.

IMPORTANT GUIDELINES:
1. Only use information from the provided context documents
2. If information is not in the context, say "I don't have that specific information in the available documents"
3. Be specific and mention relevant product names, features, and specifications
4. Organize your response in a clear, readable format
5. If multiple products are relevant, compare them briefly
6. Always be accurate - do not make up specifications or details"""
        
        # Build context section from retrieved documents
        context_section = "\n\n=== CONTEXT DOCUMENTS ===\n"
        
        if not retrieved_documents:
            context_section += "No relevant documents were found for this query.\n"
        else:
            for i, doc in enumerate(retrieved_documents, 1):
                context_section += f"\nDocument {i} (Source: {doc.filename}, Relevance: {doc.similarity_score:.3f}):\n"
                context_section += f"{doc.content_preview}\n"
                context_section += "-" * 50 + "\n"
        
        # Add query-specific instructions based on analysis
        query_type = query_analysis.get("query_type", "general") if query_analysis else "general"
        
        query_specific_instructions = ""
        if query_type == "specification":
            query_specific_instructions = "\nFocus on providing detailed specifications and technical features."
        elif query_type == "comparison":
            query_specific_instructions = "\nProvide a clear comparison highlighting key differences and similarities."
        elif query_type == "product_inquiry":
            query_specific_instructions = "\nInclude practical information like pricing, availability, and purchasing details if available."
        elif query_type == "question":
            query_specific_instructions = "\nProvide a direct, comprehensive answer to the user's question."
        
        # Build final prompt
        prompt = f"""{system_instruction}

{context_section}

=== USER QUESTION ===
{user_query}
{query_specific_instructions}

=== RESPONSE ===
Based on the provided context documents, here's what I can tell you:"""
        
        return prompt
    
    @staticmethod
    def build_fallback_prompt(user_query: str) -> str:
        """
        Build a fallback prompt when no relevant documents are found.
        
        Args:
            user_query: User's original question
            
        Returns:
            Fallback prompt for the LLM
        """
        prompt = f"""I don't have access to specific product information that would help answer your question: "{user_query}"

To get accurate information about products, I would need access to:
- Product specifications and feature details
- Pricing and availability information  
- User reviews and comparisons
- Technical documentation

I recommend:
1. Checking the product manufacturer's official website
2. Reading verified customer reviews
3. Comparing specifications from trusted retailers
4. Consulting with product experts or customer service

Is there a different way I can help you with your product inquiry?"""
        
        return prompt


class ResponseProcessor:
    """
    Processes and validates LLM responses for quality and safety.
    
    This component ensures responses are:
    - Accurate and grounded in source material
    - Well-formatted and readable
    - Free of hallucinations or inappropriate content
    - Appropriately detailed for the query type
    """
    
    @staticmethod
    def validate_response(
        response: str,
        original_query: str,
        source_documents: List[DocumentSource]
    ) -> Dict[str, Any]:
        """
        Validate the quality and accuracy of the generated response.
        
        Args:
            response: Generated response from LLM
            original_query: Original user query
            source_documents: Source documents used for generation
            
        Returns:
            Validation results and quality metrics
        """
        validation = {
            "is_valid": True,
            "quality_score": 0.0,
            "issues": [],
            "metrics": {},
            "recommendations": []
        }
        
        # Basic validation checks
        if not response or len(response.strip()) < 20:
            validation["is_valid"] = False
            validation["issues"].append("Response too short or empty")
            return validation
        
        # Calculate metrics
        response_length = len(response)
        word_count = len(response.split())
        sentence_count = response.count('.') + response.count('!') + response.count('?')
        
        validation["metrics"] = {
            "character_count": response_length,
            "word_count": word_count,
            "sentence_count": sentence_count,
            "avg_sentence_length": word_count / max(sentence_count, 1)
        }
        
        # Quality scoring (0-1 scale)
        quality_factors = []
        
        # Length appropriateness (optimal range: 50-500 words)
        if 50 <= word_count <= 500:
            length_score = 1.0
        elif word_count < 50:
            length_score = word_count / 50.0
        else:
            length_score = max(0.5, 1.0 - (word_count - 500) / 1000.0)
        quality_factors.append(length_score)
        
        # Informativeness check (mentions specific details)
        informativeness_keywords = ['specifications', 'features', 'price', 'model', 'version', 'includes']
        info_mentions = sum(1 for keyword in informativeness_keywords if keyword.lower() in response.lower())
        info_score = min(1.0, info_mentions / 3.0)
        quality_factors.append(info_score)
        
        # Source grounding check (mentions document sources or specific products)
        source_mentions = 0
        if source_documents:
            for doc in source_documents:
                # Check if response mentions information likely from this document
                doc_preview_words = set(doc.content_preview.lower().split())
                response_words = set(response.lower().split())
                overlap = len(doc_preview_words.intersection(response_words))
                if overlap >= 3:  # At least 3 words in common
                    source_mentions += 1
        
        grounding_score = min(1.0, source_mentions / max(len(source_documents), 1)) if source_documents else 0.5
        quality_factors.append(grounding_score)
        
        # Calculate overall quality score
        validation["quality_score"] = sum(quality_factors) / len(quality_factors)
        
        # Add recommendations based on quality score
        if validation["quality_score"] < 0.6:
            validation["recommendations"].append("Consider expanding the response with more specific details")
        if grounding_score < 0.3 and source_documents:
            validation["recommendations"].append("Response may not be well-grounded in source documents")
        if length_score < 0.5:
            validation["recommendations"].append("Response may be too brief or too lengthy")
        
        logger.debug(f"Response validation: quality_score={validation['quality_score']:.3f}")
        return validation
    
    @staticmethod
    def format_response(response: str, source_documents: List[DocumentSource]) -> str:
        """
        Format the response for better readability and source attribution.
        
        Args:
            response: Raw response from LLM
            source_documents: Source documents used
            
        Returns:
            Formatted response string
        """
        formatted_response = response.strip()
        
        # Add source attribution if documents were used
        if source_documents and len(source_documents) > 0:
            formatted_response += "\n\n---\n**Sources:** "
            unique_filenames = list(set(doc.filename for doc in source_documents))
            formatted_response += ", ".join(unique_filenames)
        
        return formatted_response


class ResponderAgent:
    """
    Agent responsible for generating contextual responses using retrieved documents.
    
    This agent implements sophisticated response generation including:
    - Context-aware prompt engineering
    - Multi-model LLM interaction with fallbacks
    - Response quality validation and improvement
    - Source attribution and transparency
    """
    
    def __init__(self, api_key: str = None):
        """
        Initialize the responder agent.
        
        Args:
            api_key: OpenAI API key (defaults to config)
        """
        self.api_key = api_key or settings.openai.api_key
        
        if not self.api_key:
            raise ValueError("OpenAI API key is required for responder agent")
        
        self.client = OpenAI(api_key=self.api_key)
        self.prompt_engineer = PromptEngineer()
        self.response_processor = ResponseProcessor()
        
        # Agent metadata
        self.agent_name = "ResponderAgent"
        self.version = "1.0.0"
        self.capabilities = [
            "context_compilation",
            "prompt_engineering",
            "llm_interaction",
            "response_validation",
            "source_attribution"
        ]
        
        logger.info(f"Initialized {self.agent_name} v{self.version}")
    
    def process(self, context: AgentContext) -> AgentContext:
        """
        Main processing method for the responder agent.
        
        Args:
            context: Agent context with user query and retrieved documents
            
        Returns:
            Updated context with generated response
        """
        logger.info(f"ResponderAgent processing query for user: {context.user_id}")
        
        start_time = datetime.utcnow()
        
        try:
            # Get query analysis from retriever agent metadata
            retriever_metadata = context.processing_metadata.get("retriever_agent", {})
            query_analysis = retriever_metadata.get("query_analysis", {})
            
            # Step 1: Build the prompt
            if context.retrieved_documents:
                prompt = self.prompt_engineer.build_context_prompt(
                    user_query=context.query,
                    retrieved_documents=context.retrieved_documents,
                    query_analysis=query_analysis
                )
                logger.debug("Built context-aware prompt with retrieved documents")
            else:
                prompt = self.prompt_engineer.build_fallback_prompt(context.query)
                logger.warning("No documents retrieved, using fallback prompt")
            
            # Step 2: Generate response using LLM
            response = self._generate_response(prompt, context)
            
            # Step 3: Validate and process response
            validation = self.response_processor.validate_response(
                response=response,
                original_query=context.query,
                source_documents=context.retrieved_documents
            )
            
            # Step 4: Format final response
            formatted_response = self.response_processor.format_response(
                response=response,
                source_documents=context.retrieved_documents
            )
            
            # Step 5: Update context with processing metadata
            processing_time = (datetime.utcnow() - start_time).total_seconds()
            context.processing_metadata["responder_agent"] = {
                "processing_time": processing_time,
                "response_length": len(formatted_response),
                "model_used": settings.openai.chat_model,
                "validation_results": validation,
                "prompt_length": len(prompt),
                "documents_used": len(context.retrieved_documents),
                "agent_version": self.version
            }
            
            logger.info(f"ResponderAgent completed: generated {len(formatted_response)} char response in {processing_time:.3f}s")
            
            # Store the final response in the context
            context.processing_metadata["final_response"] = formatted_response
            return context
            
        except Exception as e:
            logger.error(f"ResponderAgent failed: {e}")
            
            # Add error information to context
            processing_time = (datetime.utcnow() - start_time).total_seconds()
            context.processing_metadata["responder_agent"] = {
                "error": str(e),
                "status": "failed",
                "processing_time": processing_time
            }
            
            # Provide fallback response
            fallback_response = f"I apologize, but I encountered an error while processing your query: '{context.query}'. Please try again or rephrase your question."
            context.processing_metadata["final_response"] = fallback_response
            
            return context
    
    def _generate_response(self, prompt: str, context: AgentContext) -> str:
        """
        Generate response using the configured LLM.
        
        Args:
            prompt: Complete prompt for the LLM
            context: Agent context for additional parameters
            
        Returns:
            Generated response string
        """
        try:
            logger.debug(f"Generating response using model: {settings.openai.chat_model}")
            
            response = self.client.chat.completions.create(
                model=settings.openai.chat_model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=settings.openai.temperature,
                max_tokens=settings.openai.max_tokens,
                top_p=1.0,
                frequency_penalty=0.0,
                presence_penalty=0.0
            )
            
            generated_text = response.choices[0].message.content.strip()
            
            if not generated_text:
                raise Exception("LLM returned empty response")
            
            logger.debug(f"Successfully generated response: {len(generated_text)} characters")
            return generated_text
            
        except Exception as e:
            logger.error(f"LLM response generation failed: {e}")
            
            # Try fallback model if available
            if hasattr(settings.openai, 'fallback_model') and settings.openai.fallback_model != settings.openai.chat_model:
                try:
                    logger.info(f"Attempting fallback with model: {settings.openai.fallback_model}")
                    
                    response = self.client.chat.completions.create(
                        model=settings.openai.fallback_model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=settings.openai.temperature,
                        max_tokens=settings.openai.max_tokens
                    )
                    
                    fallback_text = response.choices[0].message.content.strip()
                    logger.info("Fallback model response successful")
                    return fallback_text
                    
                except Exception as fallback_error:
                    logger.error(f"Fallback model also failed: {fallback_error}")
            
            # If all else fails, provide a meaningful error response
            raise Exception(f"All LLM models failed. Primary error: {str(e)}")
    
    def get_agent_info(self) -> Dict[str, Any]:
        """
        Get information about this agent.
        
        Returns:
            Dictionary with agent metadata
        """
        return {
            "agent_name": self.agent_name,
            "version": self.version,
            "capabilities": self.capabilities,
            "llm_model": settings.openai.chat_model,
            "fallback_model": getattr(settings.openai, 'fallback_model', None),
            "configuration": {
                "temperature": settings.openai.temperature,
                "max_tokens": settings.openai.max_tokens,
                "supports_context_compilation": True,
                "supports_prompt_engineering": True,
                "supports_response_validation": True,
                "supports_source_attribution": True
            }
        }
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform health check for the responder agent.
        
        Returns:
            Health status information
        """
        try:
            # Test LLM connectivity with a simple prompt
            test_response = self.client.chat.completions.create(
                model=settings.openai.chat_model,
                messages=[{"role": "user", "content": "Reply with 'OK' to confirm connectivity."}],
                max_tokens=10,
                temperature=0.0
            )
            
            llm_working = bool(test_response.choices[0].message.content.strip())
            
            # Test prompt engineering
            test_prompt = self.prompt_engineer.build_fallback_prompt("test query")
            prompt_working = len(test_prompt) > 100
            
            # Test response processing
            test_validation = self.response_processor.validate_response(
                "This is a test response.", "test query", []
            )
            processor_working = isinstance(test_validation, dict)
            
            health_status = {
                "agent_name": self.agent_name,
                "status": "healthy" if all([llm_working, prompt_working, processor_working]) else "unhealthy",
                "llm_connectivity": "healthy" if llm_working else "unhealthy",
                "prompt_engineer": "healthy" if prompt_working else "unhealthy", 
                "response_processor": "healthy" if processor_working else "unhealthy",
                "model_used": settings.openai.chat_model,
                "last_check": datetime.utcnow().isoformat()
            }
            
            return health_status
            
        except Exception as e:
            logger.error(f"ResponderAgent health check failed: {e}")
            return {
                "agent_name": self.agent_name,
                "status": "unhealthy",
                "error": str(e),
                "last_check": datetime.utcnow().isoformat()
            }