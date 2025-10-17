"""
PDF text extraction and processing utilities with OCR support.
"""

import os
import fitz  # PyMuPDF
from typing import List, Tuple
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

try:
    import pytesseract
    import pdf2image
    from PIL import Image
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

from app.utils.logger import get_logger
from app.utils.config import (
    CHUNK_SIZE, CHUNK_OVERLAP, EXTERNAL_DATA_DIR, SUPPORTED_PDF_EXTENSIONS,
    OCR_MIN_TEXT_LENGTH, OCR_DPI, OCR_LANG
)

logger = get_logger('pdf_processor')


class PDFProcessor:
    """Handles PDF text extraction and document processing with OCR support."""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )
        self.ocr_available = OCR_AVAILABLE
        if self.ocr_available:
            logger.info("PDFProcessor initialized with OCR support")
        else:
            logger.info("PDFProcessor initialized without OCR support (install pytesseract, pdf2image, Pillow for OCR)")
        
        # Try to detect Tesseract installation
        if self.ocr_available:
            try:
                pytesseract.get_tesseract_version()
                logger.info("Tesseract OCR engine detected and ready")
            except Exception as e:
                logger.warning(f"Tesseract not found or not properly configured: {e}")
                logger.warning("OCR functionality will be disabled. Install Tesseract: https://github.com/tesseract-ocr/tesseract")
                self.ocr_available = False
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract text from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text as string
            
        Raises:
            Exception: If PDF processing fails
        """
        logger.info(f"Starting text extraction from PDF: {pdf_path}")
        
        try:
            doc = fitz.open(pdf_path)
            text = ""
            page_count = 0
            
            for page in doc:
                text += page.get_text("text")
                page_count += 1
            
            doc.close()
            
            logger.info(f"Successfully extracted text from {page_count} pages in {pdf_path}")
            logger.debug(f"Extracted text length: {len(text)} characters")
            
            return text
            
        except Exception as e:
            logger.error(f"Error extracting text from {pdf_path}: {str(e)}")
            raise
    
    def extract_text_with_ocr(self, pdf_path: str) -> str:
        """
        Extract text from PDF using OCR (for scanned documents).
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text as string
            
        Raises:
            Exception: If OCR processing fails
        """
        if not self.ocr_available:
            raise Exception("OCR not available. Please install pytesseract, pdf2image, and Pillow")
        
        logger.info(f"Starting OCR text extraction from PDF: {pdf_path}")
        
        try:
            # Convert PDF to images
            logger.info("Converting PDF pages to images...")
            images = pdf2image.convert_from_path(
                pdf_path, 
                dpi=OCR_DPI,
                fmt='jpeg'
            )
            
            text = ""
            page_count = 0
            
            # Process each page with OCR
            for i, image in enumerate(images):
                logger.debug(f"Processing page {i + 1} with OCR...")
                page_text = pytesseract.image_to_string(image, lang=OCR_LANG)
                text += f"\n--- Page {i + 1} ---\n{page_text}\n"
                page_count += 1
            
            logger.info(f"Successfully extracted text using OCR from {page_count} pages in {pdf_path}")
            logger.debug(f"OCR extracted text length: {len(text)} characters")
            
            return text
            
        except Exception as e:
            logger.error(f"Error extracting text with OCR from {pdf_path}: {str(e)}")
            raise
    
    def is_text_extraction_successful(self, text: str) -> bool:
        """
        Check if text extraction was successful by analyzing the extracted text.
        
        Args:
            text: Extracted text to analyze
            
        Returns:
            True if extraction appears successful, False otherwise
        """
        # Remove whitespace and check length
        cleaned_text = text.strip()
        
        # Check if we have sufficient text content
        if len(cleaned_text) < OCR_MIN_TEXT_LENGTH:
            logger.debug(f"Text too short ({len(cleaned_text)} chars), considering extraction unsuccessful")
            return False
        
        # Check for meaningful content (not just special characters or numbers)
        # Count alphabetic characters
        alpha_count = sum(1 for c in cleaned_text if c.isalpha())
        alpha_ratio = alpha_count / len(cleaned_text) if len(cleaned_text) > 0 else 0
        
        # We want at least 10% alphabetic characters for meaningful text
        if alpha_ratio < 0.1:
            logger.debug(f"Text appears to be mostly non-alphabetic ({alpha_ratio:.2%} alphabetic), considering extraction unsuccessful")
            return False
        
        logger.debug(f"Text extraction appears successful ({len(cleaned_text)} chars, {alpha_ratio:.2%} alphabetic)")
        return True
    
    def extract_text_with_fallback(self, pdf_path: str) -> str:
        """
        Extract text from PDF with OCR fallback for scanned documents.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text as string
        """
        logger.info(f"Extracting text from PDF with OCR fallback: {pdf_path}")
        
        try:
            # First, try standard text extraction
            text = self.extract_text_from_pdf(pdf_path)
            
            # Check if extraction was successful
            if self.is_text_extraction_successful(text):
                logger.info("Standard text extraction successful")
                return text
            else:
                logger.info("Standard text extraction insufficient, falling back to OCR")
                
                if not self.ocr_available:
                    logger.warning("OCR not available, returning limited text")
                    return text
                
                # Fall back to OCR
                ocr_text = self.extract_text_with_ocr(pdf_path)
                
                if self.is_text_extraction_successful(ocr_text):
                    logger.info("OCR text extraction successful")
                    return ocr_text
                else:
                    logger.warning("Both standard and OCR extraction produced insufficient text")
                    return ocr_text  # Return OCR result even if not ideal
                    
        except Exception as e:
            logger.error(f"Error in text extraction with fallback: {str(e)}")
            raise
    
    def split_text_into_chunks(self, text: str) -> List[str]:
        """
        Split text into smaller chunks for processing.
        
        Args:
            text: Text to split
            
        Returns:
            List of text chunks
        """
        logger.debug(f"Splitting text of length {len(text)} into chunks")
        chunks = self.text_splitter.split_text(text)
        logger.info(f"Text split into {len(chunks)} chunks")
        return chunks
    
    def create_documents(self, chunks: List[str], pdf_id: str) -> List[Document]:
        """
        Create Document objects from text chunks.
        
        Args:
            chunks: List of text chunks
            pdf_id: Identifier for the PDF source
            
        Returns:
            List of Document objects
        """
        logger.debug(f"Creating {len(chunks)} documents for {pdf_id}")
        
        docs = [
            Document(
                page_content=chunk,
                metadata={"source": pdf_id}
            )
            for chunk in chunks
        ]
        
        logger.info(f"Created {len(docs)} documents for {pdf_id}")
        return docs
    
    def process_pdf(self, pdf_path: str, pdf_id: str) -> List[Document]:
        """
        Complete processing pipeline for a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            pdf_id: Identifier for the PDF
            
        Returns:
            List of Document objects ready for embedding
        """
        logger.info(f"Processing PDF {pdf_id} from {pdf_path}")
        
        try:
            # Extract text with OCR fallback for scanned documents
            text = self.extract_text_with_fallback(pdf_path)
            
            # Split into chunks
            chunks = self.split_text_into_chunks(text)
            
            # Create documents
            documents = self.create_documents(chunks, pdf_id)
            
            logger.info(f"Successfully processed {pdf_id} into {len(documents)} documents")
            return documents
            
        except Exception as e:
            logger.error(f"Error processing PDF {pdf_id}: {str(e)}")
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
    
    def save_uploaded_file(self, uploaded_file, pdf_id: str) -> str:
        """
        Save an uploaded file to the data directory.
        
        Args:
            uploaded_file: Streamlit uploaded file object
            pdf_id: ID to assign to the PDF
            
        Returns:
            Path to the saved file
        """
        filename = f"{pdf_id}.pdf"
        file_path = os.path.join(EXTERNAL_DATA_DIR, filename)
        
        logger.info(f"Saving uploaded file as {file_path}")
        
        try:
            with open(file_path, "wb") as f:
                f.write(uploaded_file.read())
            
            logger.info(f"Successfully saved uploaded file to {file_path}")
            return file_path
            
        except Exception as e:
            logger.error(f"Error saving uploaded file: {str(e)}")
            raise