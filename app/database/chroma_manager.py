"""
Chroma database operations and vector store management.
"""

import os
from typing import Dict, List, Optional
from langchain_community.vectorstores import Chroma
from langchain.schema import Document

from app.utils.logger import get_logger
from app.utils.config import CHROMA_DB_DIR
from app.models.embeddings import get_embedding_manager

logger = get_logger('database')


class ChromaManager:
    """Manages Chroma database operations and vector stores."""
    
    def __init__(self):
        self.embedding_manager = get_embedding_manager()
        self.collections: Dict[str, Chroma] = {}
        logger.info("ChromaManager initialized")
    
    def create_collection(self, pdf_id: str, documents: List[Document]) -> Optional[Chroma]:
        """
        Create a new Chroma collection for a PDF.
        
        Args:
            pdf_id: Identifier for the PDF
            documents: List of documents to add to the collection
            
        Returns:
            Chroma database instance or None if no documents
        """
        logger.info(f"Creating Chroma collection for {pdf_id}")
        
        # Check if documents list is empty
        if not documents or len(documents) == 0:
            logger.warning(f"No documents provided for {pdf_id}. Skipping collection creation.")
            return None
        
        try:
            db_path = os.path.join(CHROMA_DB_DIR, pdf_id)
            os.makedirs(db_path, exist_ok=True)
            
            logger.info(f"Creating Chroma database for {pdf_id} at {db_path} with {len(documents)} documents")
            
            db = Chroma.from_documents(
                documents,
                self.embedding_manager.embedding_model,
                persist_directory=db_path
            )
            
            db.persist()
            self.collections[pdf_id] = db
            
            logger.info(f"Successfully created and persisted collection for {pdf_id}")
            return db
            
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Error creating collection for {pdf_id}: {error_msg}")
            
            # Handle dimension mismatch - clear the problematic database
            if "expecting embedding with dimension" in error_msg:
                logger.warning(f"Dimension mismatch detected for {pdf_id}. Clearing old database and retrying...")
                try:
                    import shutil
                    db_path = os.path.join(CHROMA_DB_DIR, pdf_id)
                    if os.path.exists(db_path):
                        # Try to clear and recreate with a new collection name
                        new_pdf_id = f"{pdf_id}_v2"
                        new_db_path = os.path.join(CHROMA_DB_DIR, new_pdf_id)
                        os.makedirs(new_db_path, exist_ok=True)
                        
                        logger.info(f"Retrying with new collection name: {new_pdf_id}")
                        db = Chroma.from_documents(
                            documents,
                            self.embedding_manager.embedding_model,
                            persist_directory=new_db_path
                        )
                        
                        db.persist()
                        self.collections[new_pdf_id] = db
                        
                        logger.info(f"Successfully created collection with new name: {new_pdf_id}")
                        return db
                        
                except Exception as retry_error:
                    logger.error(f"Retry failed for {pdf_id}: {str(retry_error)}")
                    raise
            
            raise
    
    def load_existing_collection(self, pdf_id: str) -> Optional[Chroma]:
        """
        Load an existing Chroma collection.
        
        Args:
            pdf_id: Identifier for the PDF
            
        Returns:
            Chroma database instance if exists, None otherwise
        """
        logger.info(f"Loading existing collection for {pdf_id}")
        
        try:
            db_path = os.path.join(CHROMA_DB_DIR, pdf_id)
            
            if not os.path.exists(db_path):
                logger.info(f"No existing collection found for {pdf_id}")
                return None
            
            db = Chroma(
                persist_directory=db_path,
                embedding_function=self.embedding_manager.embedding_model
            )
            
            self.collections[pdf_id] = db
            logger.info(f"Successfully loaded existing collection for {pdf_id}")
            return db
            
        except Exception as e:
            logger.error(f"Error loading collection for {pdf_id}: {str(e)}")
            return None
    
    def get_collection(self, pdf_id: str) -> Optional[Chroma]:
        """
        Get a collection by PDF ID.
        
        Args:
            pdf_id: Identifier for the PDF
            
        Returns:
            Chroma database instance if exists
        """
        if pdf_id in self.collections:
            return self.collections[pdf_id]
        
        # Try to load existing collection
        return self.load_existing_collection(pdf_id)
    
    def delete_collection(self, pdf_id: str) -> bool:
        """
        Delete a collection and its data.
        
        Args:
            pdf_id: Identifier for the PDF
            
        Returns:
            True if deletion was successful
        """
        logger.info(f"Deleting collection for {pdf_id}")
        
        try:
            # Remove from memory
            if pdf_id in self.collections:
                del self.collections[pdf_id]
            
            # Remove from disk
            db_path = os.path.join(CHROMA_DB_DIR, pdf_id)
            if os.path.exists(db_path):
                import shutil
                shutil.rmtree(db_path)
                logger.info(f"Successfully deleted collection for {pdf_id}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error deleting collection for {pdf_id}: {str(e)}")
            return False
    
    def search_collection(self, pdf_id: str, query: str, k: int = 3) -> List[Document]:
        """
        Search a collection for relevant documents.
        
        Args:
            pdf_id: Identifier for the PDF
            query: Search query
            k: Number of documents to retrieve
            
        Returns:
            List of relevant documents
        """
        logger.info(f"Searching collection {pdf_id} for query: {query[:50]}...")
        
        try:
            collection = self.get_collection(pdf_id)
            if collection is None:
                logger.warning(f"Collection {pdf_id} not found")
                return []
            
            retriever = collection.as_retriever(search_kwargs={"k": k})
            results = retriever.get_relevant_documents(query)
            
            logger.info(f"Retrieved {len(results)} documents from {pdf_id}")
            return results
            
        except Exception as e:
            logger.error(f"Error searching collection {pdf_id}: {str(e)}")
            return []
    
    def get_all_collections(self) -> Dict[str, Chroma]:
        """
        Get all loaded collections.
        
        Returns:
            Dictionary of all collections
        """
        return self.collections.copy()
    
    def list_available_collections(self) -> List[str]:
        """
        List all available collections (both loaded and on disk).
        
        Returns:
            List of collection IDs
        """
        collections = set(self.collections.keys())
        
        # Also check for collections on disk
        if os.path.exists(CHROMA_DB_DIR):
            for item in os.listdir(CHROMA_DB_DIR):
                item_path = os.path.join(CHROMA_DB_DIR, item)
                if os.path.isdir(item_path):
                    collections.add(item)
        
        return sorted(list(collections))
    
    def get_collection_stats(self, pdf_id: str) -> Dict[str, int]:
        """
        Get statistics for a collection.
        
        Args:
            pdf_id: Identifier for the PDF
            
        Returns:
            Dictionary with collection statistics
        """
        try:
            collection = self.get_collection(pdf_id)
            if collection is None:
                return {"document_count": 0}
            
            # Get document count
            # Note: Chroma doesn't have a direct count method, so we'll use a workaround
            count = collection._collection.count()
            
            return {
                "document_count": count
            }
            
        except Exception as e:
            logger.error(f"Error getting stats for collection {pdf_id}: {str(e)}")
            return {"document_count": 0}