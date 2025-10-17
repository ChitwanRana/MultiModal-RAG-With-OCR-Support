"""
Query processing and LLM interaction logic.
"""

from typing import Dict, List
from langchain_openai import AzureChatOpenAI
from langchain_community.vectorstores import Chroma

from app.utils.logger import get_logger
from app.utils.config import (
    LLM_TEMPERATURE, 
    RETRIEVAL_K,
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_DEPLOYMENT_NAME,
    AZURE_OPENAI_API_VERSION
)

logger = get_logger('query_processor')


class QueryProcessor:
    """Handles query processing and LLM interactions."""
    
    def __init__(self):
        self.llm = AzureChatOpenAI(
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
            azure_deployment=AZURE_OPENAI_DEPLOYMENT_NAME,
            openai_api_version=AZURE_OPENAI_API_VERSION,
            api_key=AZURE_OPENAI_API_KEY,
            temperature=LLM_TEMPERATURE
        )
        logger.info(f"QueryProcessor initialized with Azure OpenAI deployment: {AZURE_OPENAI_DEPLOYMENT_NAME}")
    
    def detect_mentioned_pdfs(self, query: str, available_pdfs: List[str]) -> List[str]:
        """
        Detect which PDFs are mentioned in the query.
        
        Args:
            query: User query
            available_pdfs: List of available PDF IDs
            
        Returns:
            List of PDF IDs mentioned in the query
        """
        query_lower = query.lower()
        mentioned_pdfs = [pdf_id for pdf_id in available_pdfs if pdf_id in query_lower]
        
        logger.info(f"PDFs mentioned in query: {mentioned_pdfs}")
        
        # If no specific PDFs mentioned, search all
        if not mentioned_pdfs:
            mentioned_pdfs = available_pdfs
            logger.info(f"No specific PDFs mentioned, searching all: {mentioned_pdfs}")
        
        return mentioned_pdfs
    
    def retrieve_context(self, query: str, collections: Dict[str, Chroma]) -> str:
        """
        Retrieve relevant context from PDF collections.
        
        Args:
            query: User query
            collections: Dictionary of PDF collections
            
        Returns:
            Combined context string
        """
        logger.info(f"Retrieving context for query: {query[:50]}...")
        
        # Detect which PDFs to search
        mentioned_pdfs = self.detect_mentioned_pdfs(query, list(collections.keys()))
        
        context = ""
        
        for pdf_id in mentioned_pdfs:
            if pdf_id not in collections:
                logger.warning(f"Collection {pdf_id} not available")
                continue
            
            logger.info(f"Retrieving context from {pdf_id}")
            
            try:
                retriever = collections[pdf_id].as_retriever(
                    search_kwargs={"k": RETRIEVAL_K}
                )
                results = retriever.get_relevant_documents(query)
                
                logger.info(f"Retrieved {len(results)} documents from {pdf_id}")
                
                context += f"\n--- CONTEXT FROM {pdf_id.upper()} ---\n"
                for result in results:
                    context += result.page_content + "\n"
                    
            except Exception as e:
                logger.error(f"Error retrieving from {pdf_id}: {str(e)}")
                continue
        
        logger.info(f"Total context length: {len(context)} characters")
        return context
    
    def generate_prompt(self, query: str, context: str) -> str:
        """
        Generate a prompt for the LLM.
        
        Args:
            query: User query
            context: Retrieved context
            
        Returns:
            Formatted prompt string
        """
        prompt = f"""
You are an AI assistant that compares and answers based on the PDFs uploaded.
Here is the question:
{query}

Here are the retrieved contexts:
{context}

Provide a detailed, grounded answer referring to the correct PDF IDs.
"""
        return prompt
    
    def process_query(self, query: str, collections: Dict[str, Chroma]) -> str:
        """
        Process a user query and generate a response.
        
        Args:
            query: User query
            collections: Dictionary of PDF collections
            
        Returns:
            Generated response
        """
        logger.info(f"Processing query: {query}")
        
        try:
            # Retrieve relevant context
            context = self.retrieve_context(query, collections)
            
            # Generate prompt
            prompt = self.generate_prompt(query, context)
            
            # Get LLM response
            logger.info("Sending query to LLM")
            response = self.llm.invoke(prompt).content
            
            logger.info("Successfully received response from LLM")
            logger.debug(f"Response length: {len(response)} characters")
            
            return response
            
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}")
            return f"Sorry, there was an error processing your query: {str(e)}"
    
    def validate_query(self, query: str) -> bool:
        """
        Validate if a query is suitable for processing.
        
        Args:
            query: User query
            
        Returns:
            True if query is valid
        """
        if not query or not query.strip():
            logger.warning("Empty query received")
            return False
        
        if len(query.strip()) < 3:
            logger.warning("Query too short")
            return False
        
        return True