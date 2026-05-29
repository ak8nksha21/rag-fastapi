import os
import logging
from fastapi import FastAPI, UploadFile, File, Query, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from contextlib import asynccontextmanager

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Relative directory imports
from ingestion.index import add_document_to_db
from retrieval.search import generate_rag_answer

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Ensure absolute paths relative to app.py file location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "uploads")
CHROMA_DIR = os.path.join(BASE_DIR, "data", "chroma")

# Ensure required directories exist at startup
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)

# Global variables for models and DB
embeddings = None
db = None
tokenizer = None
model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages the lifecycle of global models, loading them once on startup
    and releasing them on shutdown. Safe offline loading is fully supported.
    """
    global embeddings, db, tokenizer, model
    
    # 1. Load HuggingFace Embeddings model globally once
    logger.info("Initializing HuggingFace Embeddings model: 'sentence-transformers/all-MiniLM-L6-v2'...")
    try:
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        logger.info("Online Embeddings model initialized successfully.")
    except Exception as e:
        logger.warning(f"Could not load Embeddings model online: {str(e)}. Attempting offline load from cache.")
        try:
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={"local_files_only": True}
            )
            logger.info("Offline Embeddings model loaded from local cache.")
        except Exception as cache_err:
            logger.critical(f"Failed to load Embeddings model globally (online/offline): {str(cache_err)}")
            raise RuntimeError("Embeddings model failed to load. Server cannot start.") from cache_err

    # 2. Initialize Chroma Vector Database
    logger.info(f"Initializing Chroma Vector Store at: {CHROMA_DIR}...")
    try:
        db = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=embeddings
        )
        logger.info("Chroma DB initialized successfully.")
    except Exception as db_err:
        logger.critical(f"Failed to initialize Chroma database: {str(db_err)}")
        raise RuntimeError("Vector Database failed to initialize.") from db_err

    # 3. Load HuggingFace Text Generation model globally once (T5)
    logger.info("Initializing Flan-T5 LLM: 'google/flan-t5-base'...")
    try:
        tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
        model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
        logger.info("Online T5 LLM initialized successfully.")
    except Exception as e:
        logger.warning(f"Could not load T5 online: {str(e)}. Attempting offline load from cache.")
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                "google/flan-t5-base",
                local_files_only=True
            )
            model = AutoModelForSeq2SeqLM.from_pretrained(
                "google/flan-t5-base",
                local_files_only=True
            )
            logger.info("Offline T5 LLM loaded from local cache.")
        except Exception as cache_err:
            logger.critical(f"Failed to load T5 LLM model globally (online/offline): {str(cache_err)}")
            raise RuntimeError("LLM failed to load. Server cannot start.") from cache_err

    # Logging checkpoints
    print("[LOG] index created: Global Embeddings and T5 Models ready.")
    
    yield
    
    # Shutdown lifecycle cleanup
    logger.info("Shutting down AetherRAG service. Cleaning up local instances...")
    embeddings = None
    db = None
    tokenizer = None
    model = None

# Initialize FastAPI with lifespan management
app = FastAPI(
    title="AetherRAG - Local Document Intelligence API",
    description="FastAPI + ChromaDB + Flan-T5 RAG Engine",
    version="1.0.0",
    lifespan=lifespan
)

# ----------------- ENDPOINTS -----------------

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    """
    Renders and serves the dashboard front-end page.
    """
    template_path = os.path.join(BASE_DIR, "templates", "index.html")
    if not os.path.exists(template_path):
        return HTMLResponse(
            content="<h1>Error: templates/index.html is missing.</h1>", 
            status_code=404
        )
    
    with open(template_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Uploads a document (PDF, TXT, DOCX), saves it to local data/uploads/,
    and indices it into the persistent Chroma DB using the global embeddings.
    """
    if not file:
        return JSONResponse(
            status_code=400, 
            content={"status": "error", "message": "No file uploaded."}
        )
        
    filename = file.filename
    _, ext = os.path.splitext(filename.lower())
    
    if ext not in [".pdf", ".txt", ".docx"]:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "message": f"Unsupported file type '{ext}'. Supported: PDF, TXT, DOCX."}
        )
    
    file_path = os.path.join(UPLOAD_DIR, filename)
    
    try:
        # Save file locally
        with open(file_path, "wb") as buffer:
            contents = await file.read()
            buffer.write(contents)
            
        logger.info(f"File saved successfully: {file_path}")
        
        # Load and Index document chunks into DB
        success = add_document_to_db(file_path, db)
        
        if not success:
            # Safe clean-up of corrupted or unparseable files
            if os.path.exists(file_path):
                os.remove(file_path)
            return JSONResponse(
                status_code=400,
                content={"status": "error", "message": f"File '{filename}' could not be parsed. Ensure it is not corrupted."}
            )
            
        return {
            "status": "success",
            "filename": filename,
            "message": f"File '{filename}' successfully uploaded and indexed."
        }
        
    except Exception as e:
        logger.error(f"Error handling upload for file {filename}: {str(e)}", exc_info=True)
        # Safe clean-up on exception
        if os.path.exists(file_path):
            os.remove(file_path)
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": f"Failed to ingest file: {str(e)}"}
        )


@app.get("/ask")
async def ask_question(question: str = Query(..., min_length=1)):
    """
    Answers user question from uploaded documents using similarity search
    and Flan-T5 text-to-text generation.
    """
    try:
        if db is None:
            raise HTTPException(status_code=503, detail="Vector DB not initialized.")
        if model is None or tokenizer is None:
            raise HTTPException(status_code=503, detail="LLM Generation engine not initialized.")
            
        logger.info(f"Received question: {question}")
        response = generate_rag_answer(question, db, model, tokenizer)
        return response
        
    except Exception as e:
        logger.error(f"Error processing search/ask endpoint: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": f"Failed to retrieve context and generate response: {str(e)}"}
        )


@app.get("/debug")
async def debug_status():
    """
    Debug endpoint returning document count, chunk count, and DB status.
    """
    try:
        # Check if collection exists and has chunks
        db_exists = False
        chunks_count = 0
        
        if db is not None:
            try:
                collection = db._collection
                chunks_count = collection.count()
                db_exists = True # Instance loaded
            except Exception as coll_err:
                logger.warning(f"Error reading Chroma collection counts: {str(coll_err)}")
                
        # Documents count based on files successfully saved in data/uploads/
        documents_count = 0
        if os.path.exists(UPLOAD_DIR):
            documents_count = len([
                f for f in os.listdir(UPLOAD_DIR) 
                if os.path.isfile(os.path.join(UPLOAD_DIR, f))
            ])
            
        return {
            "exists": db_exists,
            "documents_count": documents_count,
            "chunks_count": chunks_count
        }
    except Exception as e:
        logger.error(f"Error retrieving debug statistics: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": f"Error running debug status check: {str(e)}"}
        )
