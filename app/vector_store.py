import os
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
import faiss
from sentence_transformers import SentenceTransformer

class VectorStore:
    """Vector store using FAISS for similarity search"""
    
    def __init__(self, dimension=384, store_path="vector_db"):
        """Initialize vector store"""
        self.dimension = dimension
        self.store_path = Path(store_path)
        self.store_path.mkdir(exist_ok=True)
        
        # FAISS index
        self.index = faiss.IndexFlatL2(dimension)
        
        # Storage
        self.chunks = []
        self.metadatas = []
        self.filenames = []
        
        # Embedding model
        print("Loading embedding model...")
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        print("Embedding model loaded")
        
        # Load existing data
        self._load()
    
    def add_texts(self, texts, metadatas=None):
        """Add texts to the vector store"""
        if not texts:
            return 0
        
        print(f"Adding {len(texts)} chunks to vector store...")
        
        # Generate embeddings
        embeddings = self.embedder.encode(texts, show_progress_bar=False)
        
        # Add to FAISS
        self.index.add(embeddings.astype('float32'))
        
        # Store texts and metadata
        for i, text in enumerate(texts):
            self.chunks.append(text)
            if metadatas and i < len(metadatas):
                self.metadatas.append(metadatas[i])
            else:
                self.metadatas.append({})
            self.filenames.append(metadatas[i].get('filename', 'unknown') if metadatas else 'unknown')
        
        # Save to disk
        self._save()
        print(f"Added {len(texts)} chunks (total: {len(self.chunks)})")
        
        return len(texts)
    
    def search(self, query, top_k=3, filters=None):
        """Search for similar texts with optional filters"""
        if self.index.ntotal == 0:
            return []
        
        # Generate query embedding
        query_embedding = self.embedder.encode([query])[0]
        query_embedding = query_embedding.reshape(1, -1).astype('float32')
        
        # Search
        distances, indices = self.index.search(query_embedding, min(top_k * 3, self.index.ntotal))
        
        # Apply filters
        results = []
        for i, idx in enumerate(indices[0]):
            if idx == -1 or idx >= len(self.chunks):
                continue
            
            # Check metadata filters
            if filters:
                matched = True
                for key, value in filters.items():
                    if not value:
                        continue
                    if key not in self.metadatas[idx]:
                        matched = False
                        break
                    if str(self.metadatas[idx][key]) != str(value):
                        matched = False
                        break
                if not matched:
                    continue
            
            results.append({
                'text': self.chunks[idx],
                'metadata': self.metadatas[idx],
                'score': float(distances[0][i])
            })
            
            if len(results) >= top_k:
                break
        
        return results
    
    def _save(self):
        """Save index and metadata to disk"""
        index_path = self.store_path / "index.faiss"
        faiss.write_index(self.index, str(index_path))
        
        data_path = self.store_path / "data.pkl"
        with open(data_path, 'wb') as f:
            pickle.dump({
                'chunks': self.chunks,
                'metadatas': self.metadatas,
                'filenames': self.filenames
            }, f)
    
    def _load(self):
        """Load index and metadata from disk"""
        index_path = self.store_path / "index.faiss"
        data_path = self.store_path / "data.pkl"
        
        if index_path.exists() and data_path.exists():
            try:
                self.index = faiss.read_index(str(index_path))
                with open(data_path, 'rb') as f:
                    data = pickle.load(f)
                self.chunks = data['chunks']
                self.metadatas = data['metadatas']
                self.filenames = data['filenames']
                print(f"Loaded {len(self.chunks)} chunks from disk")
            except Exception as e:
                print(f"Could not load: {e}")
    
    def clear(self):
        """Clear all data"""
        import shutil
        shutil.rmtree(self.store_path)
        self.store_path.mkdir()
        self.chunks = []
        self.metadatas = []
        self.filenames = []
        self.index = faiss.IndexFlatL2(self.dimension)
        self._save()
        print("Vector store cleared")
    
    def get_status(self):
        """Get store status"""
        return {
            "total_chunks": len(self.chunks),
            "unique_documents": len(set(self.filenames)),
            "dimension": self.dimension,
            "has_index": self.index.ntotal > 0,
            "languages": list(set([m.get('language', 'unknown') for m in self.metadatas]))
        }