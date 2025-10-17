"""
Embedding model initialization and management.
"""

from typing import Optional
from langchain_openai import AzureOpenAIEmbeddings

from app.utils.logger import get_logger
from app.utils.config import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_EMBEDDING_MODEL,
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
    AZURE_OPENAI_API_VERSION
)

logger = get_logger('embeddings')


class EmbeddingManager:
    """Manages embedding model initialization and operations."""
    
    _instance: Optional['EmbeddingManager'] = None
    _embedding_model: Optional[AzureOpenAIEmbeddings] = None
    
    def __new__(cls) -> 'EmbeddingManager':
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._embedding_model is None:
            self._initialize_embedding_model()
    
    def _initialize_embedding_model(self) -> None:
        """Initialize the Azure OpenAI embedding model."""
        logger.info(f"Initializing Azure OpenAI embedding model: {AZURE_OPENAI_EMBEDDING_MODEL}")
        
        try:
            # Validate required environment variables
            if not AZURE_OPENAI_API_KEY:
                raise ValueError("AZURE_OPENAI_API_KEY environment variable is required")
            if not AZURE_OPENAI_ENDPOINT:
                raise ValueError("AZURE_OPENAI_ENDPOINT environment variable is required")
            
            logger.info(f"Using deployment: {AZURE_OPENAI_EMBEDDING_DEPLOYMENT}")
            logger.info(f"Using endpoint: {AZURE_OPENAI_ENDPOINT}")
            
            self._embedding_model = AzureOpenAIEmbeddings(
                azure_endpoint=AZURE_OPENAI_ENDPOINT,
                api_key=AZURE_OPENAI_API_KEY,
                api_version=AZURE_OPENAI_API_VERSION,
                deployment=AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
                model=AZURE_OPENAI_EMBEDDING_MODEL
            )
            logger.info(f"Successfully initialized Azure OpenAI embedding model: {AZURE_OPENAI_EMBEDDING_MODEL}")
            
        except Exception as e:
            logger.error(f"Error initializing Azure OpenAI embedding model: {str(e)}")
            if "DeploymentNotFound" in str(e):
                logger.error(f"Deployment '{AZURE_OPENAI_EMBEDDING_DEPLOYMENT}' not found. Please create the deployment in Azure OpenAI Studio.")
                logger.error("Run 'python check_deployments.py' to see available options.")
            raise
    
    @property
    def embedding_model(self) -> AzureOpenAIEmbeddings:
        """Get the Azure OpenAI embedding model instance."""
        if self._embedding_model is None:
            self._initialize_embedding_model()
        return self._embedding_model
    
    def embed_query(self, query: str) -> list:
        """
        Embed a query string.
        
        Args:
            query: Query string to embed
            
        Returns:
            Embedding vector as list
        """
        logger.debug(f"Embedding query of length {len(query)}")
        try:
            embedding = self.embedding_model.embed_query(query)
            logger.debug(f"Generated embedding of dimension {len(embedding)}")
            return embedding
        except Exception as e:
            logger.error(f"Error embedding query: {str(e)}")
            raise
    
    def embed_documents(self, documents: list) -> list:
        """
        Embed a list of documents.
        
        Args:
            documents: List of document strings
            
        Returns:
            List of embedding vectors
        """
        logger.debug(f"Embedding {len(documents)} documents")
        try:
            embeddings = self.embedding_model.embed_documents(documents)
            logger.debug(f"Generated {len(embeddings)} embeddings")
            return embeddings
        except Exception as e:
            logger.error(f"Error embedding documents: {str(e)}")
            raise


# Global instance
def get_embedding_manager() -> EmbeddingManager:
    """Get the singleton embedding manager instance."""
    return EmbeddingManager()