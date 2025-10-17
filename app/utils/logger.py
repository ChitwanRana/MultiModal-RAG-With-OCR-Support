"""
Centralized logging configuration for the Multi-PDF RAG application.
This module provides consistent logging setup across all components.
"""

import os
import logging
from typing import Optional


class AppLogger:
    """Centralized logger configuration for the application."""
    
    _instance: Optional['AppLogger'] = None
    _initialized: bool = False
    
    def __new__(cls) -> 'AppLogger':
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            self.setup_logging()
            self._initialized = True
    
    def setup_logging(self) -> None:
        """Set up logging configuration with file and console handlers."""
        # Ensure logs directory exists
        os.makedirs("app/logs", exist_ok=True)
        
        # Configure logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('app/logs/app.log', encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        
        # Create specific loggers for different components
        self._setup_component_loggers()
    
    def _setup_component_loggers(self) -> None:
        """Set up specific loggers for different application components."""
        # PDF processing logger
        pdf_logger = logging.getLogger('pdf_processor')
        pdf_handler = logging.FileHandler('app/logs/pdf_processing.log', encoding='utf-8')
        pdf_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        pdf_logger.addHandler(pdf_handler)
        
        # Database operations logger
        db_logger = logging.getLogger('database')
        db_handler = logging.FileHandler('app/logs/database.log', encoding='utf-8')
        db_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        db_logger.addHandler(db_handler)
        
        # Query processing logger
        query_logger = logging.getLogger('query_processor')
        query_handler = logging.FileHandler('app/logs/query_processing.log', encoding='utf-8')
        query_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        query_logger.addHandler(query_handler)
    
    @staticmethod
    def get_logger(name: str) -> logging.Logger:
        """Get a logger instance for the specified component."""
        return logging.getLogger(name)


# Initialize the logger when module is imported
app_logger = AppLogger()

# Convenience function to get loggers
def get_logger(name: str) -> logging.Logger:
    """Get a logger instance for the specified component."""
    return AppLogger.get_logger(name)