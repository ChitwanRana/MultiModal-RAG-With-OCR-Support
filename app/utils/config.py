"""
Application configuration and constants.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Directory paths
BASE_DIR = Path(__file__).parent.parent.parent
APP_DIR = BASE_DIR / "app"
DATA_DIR = APP_DIR / "data"
DATABASE_DIR = APP_DIR / "database"
LOGS_DIR = APP_DIR / "logs"
MODELS_DIR = APP_DIR / "models"
UTILS_DIR = APP_DIR / "utils"

# External data directory (for uploaded PDFs)
EXTERNAL_DATA_DIR = BASE_DIR / "data"
CHROMA_DB_DIR = BASE_DIR / "chroma_db"

# Embedding model configuration
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # Keep for backward compatibility
AZURE_OPENAI_EMBEDDING_MODEL = os.getenv("AZURE_OPENAI_EMBEDDING_MODEL", "text-embedding-ada-002")
AZURE_OPENAI_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-ada-002")

# Text processing configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

# OCR configuration
OCR_MIN_TEXT_LENGTH = 50  # Minimum text length to consider extraction successful
OCR_DPI = 300  # DPI for PDF to image conversion
OCR_LANG = 'eng'  # Tesseract language (eng, spa, fra, etc.)

# Retrieval configuration
RETRIEVAL_K = 3

# Azure OpenAI configuration
AZURE_OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_MODEL_NAME = os.getenv("AZURE_OPENAI_MODEL_NAME", "gpt-4o-mini")
AZURE_OPENAI_DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-mini")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")

# LLM configuration (keeping for backward compatibility)
LLM_MODEL = AZURE_OPENAI_MODEL_NAME
LLM_TEMPERATURE = 0

# File extensions
SUPPORTED_PDF_EXTENSIONS = [".pdf"]

# Ensure directories exist
def ensure_directories():
    """Ensure all required directories exist."""
    directories = [
        DATA_DIR,
        DATABASE_DIR,
        LOGS_DIR,
        EXTERNAL_DATA_DIR,
        CHROMA_DB_DIR
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

# Initialize directories when module is imported
ensure_directories()