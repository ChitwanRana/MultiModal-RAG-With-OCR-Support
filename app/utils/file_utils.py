"""
File operations and data management utilities.
"""

import os
import shutil
from typing import List, Tuple
from pathlib import Path

from app.utils.logger import get_logger
from app.utils.config import EXTERNAL_DATA_DIR, CHROMA_DB_DIR, SUPPORTED_PDF_EXTENSIONS

logger = get_logger('file_utils')


class FileManager:
    """Handles file operations and data management."""
    
    def __init__(self):
        logger.info("FileManager initialized")
    
    def save_uploaded_file(self, uploaded_file_content: bytes, filename: str) -> str:
        """
        Save uploaded file content to the data directory.
        
        Args:
            uploaded_file_content: File content as bytes
            filename: Name of the file
            
        Returns:
            Path to the saved file
        """
        file_path = os.path.join(EXTERNAL_DATA_DIR, filename)
        
        logger.info(f"Saving uploaded file as {file_path}")
        
        try:
            with open(file_path, "wb") as f:
                f.write(uploaded_file_content)
            
            logger.info(f"Successfully saved uploaded file to {file_path}")
            return file_path
            
        except Exception as e:
            logger.error(f"Error saving uploaded file: {str(e)}")
            raise
    
    def get_available_pdfs(self) -> List[Tuple[str, str]]:
        """
        Get list of available PDF files in the data directory.
        
        Returns:
            List of tuples (filename, full_path)
        """
        logger.info(f"Scanning for PDF files in {EXTERNAL_DATA_DIR}")
        
        pdf_files = []
        
        try:
            if not os.path.exists(EXTERNAL_DATA_DIR):
                logger.warning(f"Data directory does not exist: {EXTERNAL_DATA_DIR}")
                return pdf_files
            
            for filename in os.listdir(EXTERNAL_DATA_DIR):
                if any(filename.lower().endswith(ext) for ext in SUPPORTED_PDF_EXTENSIONS):
                    full_path = os.path.join(EXTERNAL_DATA_DIR, filename)
                    pdf_files.append((filename, full_path))
            
            logger.info(f"Found {len(pdf_files)} PDF files: {[f[0] for f in pdf_files]}")
            return pdf_files
            
        except Exception as e:
            logger.error(f"Error scanning PDF files: {str(e)}")
            return pdf_files
    
    def delete_pdf_file(self, filename: str) -> bool:
        """
        Delete a PDF file from the data directory.
        
        Args:
            filename: Name of the file to delete
            
        Returns:
            True if deletion was successful
        """
        file_path = os.path.join(EXTERNAL_DATA_DIR, filename)
        
        logger.info(f"Deleting PDF file: {file_path}")
        
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                logger.info(f"Successfully deleted {file_path}")
                return True
            else:
                logger.warning(f"File not found: {file_path}")
                return False
                
        except Exception as e:
            logger.error(f"Error deleting file {file_path}: {str(e)}")
            return False
    
    def cleanup_data_directory(self) -> bool:
        """
        Clean up the data directory by removing all PDF files.
        
        Returns:
            True if cleanup was successful
        """
        logger.info("Cleaning up data directory")
        
        try:
            pdf_files = self.get_available_pdfs()
            
            for filename, file_path in pdf_files:
                self.delete_pdf_file(filename)
            
            logger.info(f"Successfully cleaned up {len(pdf_files)} PDF files")
            return True
            
        except Exception as e:
            logger.error(f"Error during cleanup: {str(e)}")
            return False
    
    def cleanup_database_directory(self) -> bool:
        """
        Clean up the database directory by removing all collections.
        
        Returns:
            True if cleanup was successful
        """
        logger.info("Cleaning up database directory")
        
        try:
            if os.path.exists(CHROMA_DB_DIR):
                shutil.rmtree(CHROMA_DB_DIR)
                os.makedirs(CHROMA_DB_DIR, exist_ok=True)
                logger.info("Successfully cleaned up database directory")
            
            return True
            
        except Exception as e:
            logger.error(f"Error cleaning up database directory: {str(e)}")
            return False
    
    def get_file_size(self, file_path: str) -> int:
        """
        Get the size of a file in bytes.
        
        Args:
            file_path: Path to the file
            
        Returns:
            File size in bytes
        """
        try:
            return os.path.getsize(file_path)
        except Exception as e:
            logger.error(f"Error getting file size for {file_path}: {str(e)}")
            return 0
    
    def get_directory_size(self, directory_path: str) -> int:
        """
        Get the total size of a directory in bytes.
        
        Args:
            directory_path: Path to the directory
            
        Returns:
            Directory size in bytes
        """
        total_size = 0
        
        try:
            for dirpath, dirnames, filenames in os.walk(directory_path):
                for filename in filenames:
                    file_path = os.path.join(dirpath, filename)
                    total_size += self.get_file_size(file_path)
            
            return total_size
            
        except Exception as e:
            logger.error(f"Error getting directory size for {directory_path}: {str(e)}")
            return 0
    
    def ensure_directory_exists(self, directory_path: str) -> bool:
        """
        Ensure a directory exists, create it if it doesn't.
        
        Args:
            directory_path: Path to the directory
            
        Returns:
            True if directory exists or was created successfully
        """
        try:
            os.makedirs(directory_path, exist_ok=True)
            return True
        except Exception as e:
            logger.error(f"Error creating directory {directory_path}: {str(e)}")
            return False