import os
import logging
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_chroma import Chroma

# Set up logging format
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def load_and_split_document(file_path: str) -> List[Document]:
    """
    Loads a document (PDF, TXT, DOCX) and splits it into chunks.
    Automatically skips unsupported or corrupted files and logs the actions.
    """
    if not os.path.exists(file_path):
        logger.error(f"File not found: {file_path}")
        return []

    _, ext = os.path.splitext(file_path.lower())
    
    # Initialize appropriate loader
    try:
        if ext == ".pdf":
            logger.info(f"Loading PDF document: {file_path}")
            loader = PyPDFLoader(file_path)
        elif ext == ".txt":
            logger.info(f"Loading TXT document: {file_path}")
            # Specifying utf-8 to avoid platform-specific encoding issues
            loader = TextLoader(file_path, encoding="utf-8")
        elif ext == ".docx":
            logger.info(f"Loading DOCX document: {file_path}")
            loader = Docx2txtLoader(file_path)
        else:
            logger.warning(f"Unsupported file format skipped: {ext} for file {file_path}")
            return []
            
        # Load the document
        docs = loader.load()
        if not docs:
            logger.warning(f"No text extracted from document: {file_path}")
            return []
            
        print(f"[LOG] documents loaded: {len(docs)} pages/documents from {os.path.basename(file_path)}")
        logger.info(f"Successfully loaded {len(docs)} documents/pages from {file_path}")
        
    except Exception as e:
        logger.error(f"Error loading document {file_path}: {str(e)}", exc_info=True)
        print(f"[LOG] Error loading file {os.path.basename(file_path)}: {str(e)}")
        return []

    # Split the document
    try:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        chunks = splitter.split_documents(docs)
        print(f"[LOG] chunks created: {len(chunks)} chunks from {os.path.basename(file_path)}")
        logger.info(f"Successfully split document into {len(chunks)} chunks")
        return chunks
    except Exception as e:
        logger.error(f"Error splitting document {file_path}: {str(e)}", exc_info=True)
        return []

def add_document_to_db(file_path: str, db: Chroma) -> bool:
    """
    Loads, splits, and indexes a document in the provided Chroma database.
    """
    chunks = load_and_split_document(file_path)
    if not chunks:
        logger.warning(f"No chunks to index for document: {file_path}")
        return False
        
    try:
        logger.info(f"Indexing {len(chunks)} chunks into Chroma DB...")
        db.add_documents(chunks)
        print(f"[LOG] index created: Successfully indexed chunks for {os.path.basename(file_path)}")
        logger.info(f"Successfully indexed document: {file_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to add documents to database: {str(e)}", exc_info=True)
        return False
