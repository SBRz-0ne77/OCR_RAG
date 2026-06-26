from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime

class DocumentMetadata(BaseModel):
    filename: str
    doc_type: str = "other"
    date: Optional[str] = None
    language: str = "unknown"
    upload_date: datetime = datetime.now()

class UploadResponse(BaseModel):
    id: str
    message: str
    text_length: int
    chunk_count: int

class QueryRequest(BaseModel):
    query: str
    doc_type_filter: Optional[str] = None
    date_filter: Optional[str] = None
    top_k: int = 3

class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    used_llm: Optional[bool] = False
    model: Optional[str] = None