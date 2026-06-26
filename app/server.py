import os
import shutil
import uuid
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
import logging

from .models import UploadResponse, QueryResponse, QueryRequest
from .ocr_engine import OCREngine
from .vector_store import VectorStore
from .rag_system import RAGSystem

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Local OCR & RAG System",
    description="System for processing Bengali and English documents locally",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize directories
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Global instances
ocr_engine = None
vector_store = None
rag_system = None
system_initialized = False

def initialize_system(use_gpu=False):
    """Initialize all components"""
    global ocr_engine, vector_store, rag_system, system_initialized
    
    print("Initializing system...")
    
    try:
        print("Step 1: Loading OCR Engine...")
        ocr_engine = OCREngine(use_gpu=False)
        
        print("Step 2: Loading Vector Store...")
        vector_store = VectorStore()
        
        print("Step 3: Loading RAG System...")
        rag_system = RAGSystem(vector_store)
        
        system_initialized = True
        print("System ready")
        return True
        
    except Exception as e:
        print(f"System initialization failed: {e}")
        system_initialized = False
        return False

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Local OCR & RAG System",
        "status": "running" if system_initialized else "failed",
        "initialized": system_initialized,
        "endpoints": {
            "upload": "POST /upload",
            "query": "POST /query",
            "status": "GET /status",
            "clear": "DELETE /clear"
        }
    }

@app.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    doc_type: str = "other",
    doc_date: str = None
):
    """Upload and process a document"""
    if not system_initialized:
        raise HTTPException(503, "System not initialized. Please restart the server.")
    
    print(f"Uploading: {file.filename}")
    
    # Validate file type
    allowed_types = ['.pdf', '.png', '.jpg', '.jpeg', '.tiff', '.bmp', '.txt']
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in allowed_types:
        raise HTTPException(
            400, 
            f"Unsupported file type: {file_ext}. Allowed: {', '.join(allowed_types)}"
        )
    
    # Save file
    doc_id = str(uuid.uuid4())
    safe_filename = f"{doc_id}_{file.filename}"
    file_path = os.path.join(UPLOAD_DIR, safe_filename)
    
    try:
        # Save uploaded file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        print(f"File saved: {safe_filename}")
        
        # Extract text
        if file_ext == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            print(f"Read text file: {len(text)} characters")
        else:
            text = ocr_engine.extract_text(file_path)
        
        if not text or not text.strip():
            os.remove(file_path)
            raise HTTPException(400, "No text could be extracted from the document")
        
        # Detect language
        language = ocr_engine.detect_language(text) if file_ext != '.txt' else 'en'
        print(f"Detected language: {language}")
        
        # Chunk text
        chunks = []
        chunk_size = 500
        overlap = 50
        
        words = text.split()
        for i in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[i:i + chunk_size])
            if chunk and chunk.strip():
                chunks.append(chunk)
        
        print(f"Created {len(chunks)} chunks")
        
        # Prepare metadata
        metadata = {
            'filename': file.filename,
            'doc_type': doc_type,
            'date': doc_date if doc_date else datetime.now().strftime('%Y-%m-%d'),
            'language': language,
            'upload_date': datetime.now().isoformat()
        }
        
        # Add to vector store
        vector_store.add_texts(
            texts=chunks,
            metadatas=[metadata] * len(chunks)
        )
        
        return UploadResponse(
            id=doc_id,
            message="Document processed successfully",
            text_length=len(text),
            chunk_count=len(chunks)
        )
        
    except HTTPException:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise
        
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        logger.error(f"Upload error: {str(e)}")
        raise HTTPException(500, f"Error processing document: {str(e)}")

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Search and answer questions"""
    if not system_initialized:
        raise HTTPException(503, "System not initialized. Please restart the server.")
    
    print(f"Query: {request.query}")
    
    # Build metadata filters
    filters = {}
    if request.doc_type_filter:
        filters['doc_type'] = request.doc_type_filter
        print(f"  Filter by type: {request.doc_type_filter}")
    if request.date_filter:
        filters['date'] = request.date_filter
        print(f"  Filter by date: {request.date_filter}")
    
    try:
        result = rag_system.ask(
            query=request.query,
            filters=filters if filters else None,
            top_k=request.top_k
        )
        
        return QueryResponse(
            answer=result['answer'],
            sources=result['sources'],
            used_llm=result.get('used_llm', False),
            model=result.get('model', None)
        )
        
    except Exception as e:
        logger.error(f"Query error: {str(e)}")
        raise HTTPException(500, f"Error processing query: {str(e)}")

@app.get("/status")
async def status():
    """Get system status"""
    if not system_initialized:
        return {
            "status": "failed",
            "initialized": False,
            "message": "System initialization failed"
        }
    
    try:
        store_status = vector_store.get_status() if vector_store else {}
        ocr_info = ocr_engine.get_info() if ocr_engine else {}
        model_info = rag_system.get_model_info() if rag_system else {}
        
        return {
            "status": "running",
            "initialized": True,
            "mode": "CPU",
            "vector_store": store_status,
            "ocr": ocr_info,
            "model": model_info,
            "upload_dir": UPLOAD_DIR
        }
        
    except Exception as e:
        logger.error(f"Status error: {str(e)}")
        return {
            "status": "error",
            "message": f"Error getting status: {str(e)}"
        }

@app.delete("/clear")
async def clear():
    """Clear all data"""
    try:
        if vector_store:
            vector_store.clear()
        
        if os.path.exists(UPLOAD_DIR):
            shutil.rmtree(UPLOAD_DIR)
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        
        return {
            "message": "All data cleared successfully",
            "status": "success"
        }
        
    except Exception as e:
        logger.error(f"Clear error: {str(e)}")
        raise HTTPException(500, f"Error clearing data: {str(e)}")

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy" if system_initialized else "unhealthy",
        "initialized": system_initialized,
        "timestamp": datetime.now().isoformat()
    }

def start_server(host="0.0.0.0", port=8000, use_gpu=False):
    """Start the FastAPI server"""
    print("="*60)
    print("LOCAL OCR & RAG SYSTEM")
    print("="*60)
    
    # Initialize system
    success = initialize_system(use_gpu=False)
    
    if not success:
        print("")
        print("SERVER STARTUP FAILED")
        print("Please fix the errors above and restart.")
        print("="*60)
        return
    
    # Check Ollama
    try:
        import requests
        response = requests.get("http://localhost:11434/api/tags", timeout=2)
        if response.status_code == 200:
            data = response.json()
            models = data.get('models', [])
            if models:
                model_names = [m['name'] for m in models]
                print(f"Ollama detected. Available models: {model_names}")
                if any('llama3' in m for m in model_names):
                    print("Llama 3 available for high-quality answers")
    except:
        print("Ollama not running. Using fallback responses")
    
    # Run server
    import uvicorn
    print("")
    print("="*60)
    print(f"Server starting at: http://{host}:{port}")
    print(f"API Documentation: http://{host}:{port}/docs")
    print(f"Health Check: http://{host}:{port}/health")
    print("="*60)
    print("")
    print("Available endpoints:")
    print("  POST /upload  - Upload a document")
    print("  POST /query   - Ask a question")
    print("  GET  /status  - Check system status")
    print("  DELETE /clear - Clear all data")
    print("="*60)
    print("")
    print("Press Ctrl+C to stop the server")
    print("")
    
    uvicorn.run(app, host=host, port=port)