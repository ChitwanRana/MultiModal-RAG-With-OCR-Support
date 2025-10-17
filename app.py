import streamlit as st
import sys
import os

# Add the project root to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.utils.logger import get_logger
from app.utils.pdf_processor import PDFProcessor
from app.database.chroma_manager import ChromaManager
from app.models.query_processor import QueryProcessor
from app.utils.file_utils import FileManager

# Initialize logger
logger = get_logger('main')

# Initialize components
pdf_processor = PDFProcessor()
chroma_manager = ChromaManager()
query_processor = QueryProcessor()
file_manager = FileManager()

logger.info("Application components initialized")

# -------------------------------
# PDF LOADER
# -------------------------------
def load_pdfs():
    """Load all PDFs and create Chroma collections named pdf1, pdf2, etc."""
    logger.info("Starting PDF loading process")
    collections = {}
    
    # Get available PDF files
    pdf_files = file_manager.get_available_pdfs()
    logger.info(f"Found {len(pdf_files)} PDF files: {[f[0] for f in pdf_files]}")

    for i, (filename, pdf_path) in enumerate(pdf_files, start=1):
        pdf_id = f"pdf{i}"
        logger.info(f"Processing {filename} as {pdf_id}")
        
        try:
            # Process PDF using our modular components
            documents = pdf_processor.process_pdf(pdf_path, pdf_id)
            
            # Create collection using database manager
            db = chroma_manager.create_collection(pdf_id, documents)
            
            if db is not None:
                collections[pdf_id] = db
                logger.info(f"Successfully created collection for {pdf_id}")
            else:
                logger.warning(f"Skipped creating collection for {pdf_id} (no documents)")
            
        except Exception as e:
            logger.error(f"Error processing {filename} as {pdf_id}: {str(e)}")
            continue

    logger.info(f"PDF loading completed. Created {len(collections)} collections")
    return collections

# -------------------------------
# QUERY HANDLER
# -------------------------------
def query_pdfs(query, collections):
    """
    Parse query to detect pdf references like 'pdf1', 'pdf2'.
    Retrieve relevant context from each and combine before LLM.
    """
    logger.info(f"Processing query: {query}")
    
    try:
        response = query_processor.process_query(query, collections)
        return response
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        return f"Sorry, there was an error processing your query: {str(e)}"

# -------------------------------
# STREAMLIT UI
# -------------------------------
st.title("📚 Multi-PDF RAG with PDF ID Reference")
st.write("Upload multiple PDFs and query across them using references like *pdf1*, *pdf2*, etc.*")

uploaded_files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
if uploaded_files:
    logger.info(f"Received {len(uploaded_files)} uploaded files")
    for idx, file in enumerate(uploaded_files, start=1):
        filename = f"pdf{idx}.pdf"
        file_path = file_manager.save_uploaded_file(file.read(), filename)
        logger.info(f"Saved uploaded file as {file_path}")
    st.success("PDFs uploaded successfully! You can now query them.")

if st.button("Build Knowledge Base"):
    logger.info("Building knowledge base triggered by user")
    try:
        collections = load_pdfs()
        st.session_state.collections = collections
        logger.info(f"Knowledge base built successfully with {len(collections)} collections")
        st.success(f"Knowledge base created for {len(collections)} PDFs.")
    except Exception as e:
        logger.error(f"Error building knowledge base: {str(e)}")
        st.error(f"Error building knowledge base: {str(e)}")

if "collections" in st.session_state:
    query = st.text_area("Ask a question (e.g. Compare table 1 from pdf2 with table 3 from pdf1)")
    if st.button("Ask"):
        if query.strip():
            logger.info(f"User submitted query: {query}")
            try:
                answer = query_pdfs(query, st.session_state.collections)
                st.markdown("### 🧾 Answer")
                st.write(answer)
            except Exception as e:
                logger.error(f"Error processing query: {str(e)}")
                st.error(f"Error processing your query: {str(e)}")
        else:
            logger.warning("User submitted empty query")
            st.warning("Please enter a question.")