import requests
from typing import List, Dict, Optional

class RAGSystem:
    """RAG system for question answering using Ollama"""
    
    def __init__(self, vector_store, ollama_url="http://localhost:11434/api/generate"):
        """Initialize RAG system"""
        self.vector_store = vector_store
        self.ollama_url = ollama_url
        self.ollama_available = self._check_ollama()
        
        if self.ollama_available:
            print("Ollama detected")
            self.models = self._get_available_models()
            print(f"Available models: {self.models}")
            
            # Use Llama 3 if available
            self.active_model = None
            preferred = ['llama3', 'mistral', 'llama2']
            for model in preferred:
                if any(model in m for m in self.models):
                    self.active_model = model
                    break
            
            if self.active_model:
                print(f"Using model: {self.active_model}")
            else:
                self.active_model = self.models[0] if self.models else None
        else:
            print("Ollama not available, using fallback responses")
    
    def _check_ollama(self):
        """Check if Ollama is available"""
        try:
            response = requests.get("http://localhost:11434/api/tags", timeout=2)
            return response.status_code == 200
        except:
            return False
    
    def _get_available_models(self):
        """Get list of available Ollama models"""
        try:
            response = requests.get("http://localhost:11434/api/tags")
            if response.status_code == 200:
                data = response.json()
                return [model['name'] for model in data.get('models', [])]
        except:
            pass
        return []
    
    def ask(self, query, filters=None, top_k=3):
        """Ask a question with context from vector store"""
        # Search for relevant chunks
        results = self.vector_store.search(query, top_k=top_k, filters=filters)
        
        if not results:
            return {
                "answer": "No relevant documents found. Please upload a document first.",
                "sources": [],
                "used_llm": False
            }
        
        # Build context
        context = self._build_context(results[:3])
        
        # Get answer from LLM or fallback
        if self.ollama_available and self.active_model:
            answer = self._get_ollama_answer(query, context)
            if answer:
                return {
                    "answer": answer,
                    "sources": self._prepare_sources(results[:3]),
                    "used_llm": True,
                    "model": self.active_model
                }
        
        # Fallback
        return {
            "answer": self._get_fallback_answer(query, context),
            "sources": self._prepare_sources(results[:3]),
            "used_llm": False
        }
    
    def _build_context(self, chunks):
        """Build context from chunks"""
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            filename = chunk.get('metadata', {}).get('filename', 'Unknown')
            doc_type = chunk.get('metadata', {}).get('doc_type', 'Unknown')
            
            context_parts.append(f"""
[Source {i}: {filename} (Type: {doc_type})]
{chunk['text']}
""")
        
        return "\n\n---\n\n".join(context_parts)
    
    def _get_ollama_answer(self, query, context):
        """Get answer from Ollama"""
        try:
            prompt = f"""Answer the question based on the context below. Be concise (3-5 sentences).

Context:
{context}

Question: {query}

Answer:"""
            
            response = requests.post(
                self.ollama_url,
                json={
                    "model": self.active_model,
                    "prompt": prompt,
                    "temperature": 0.3,
                    "stream": False,
                    "options": {"num_predict": 300}
                },
                timeout=60
            )
            
            if response.status_code == 200:
                answer = response.json().get('response', '').strip()
                # Clean thinking artifacts
                answer = answer.replace("<think>", "").replace("</think>", "")
                return answer
        except Exception as e:
            print(f"Ollama error: {e}")
        
        return None
    
    def _prepare_sources(self, results):
        """Prepare sources for response"""
        sources = []
        for r in results:
            sources.append({
                'text': r['text'][:200] + "..." if len(r['text']) > 200 else r['text'],
                'metadata': r['metadata'],
                'score': r['score']
            })
        return sources
    
    def _get_fallback_answer(self, query, context):
        """Fallback answer generation"""
        sentences = context.split('.')
        key_points = [s.strip() for s in sentences if s.strip() and len(s) > 20]
        
        if key_points:
            return f"Based on the documents: {' '.join(key_points[:3])}."
        else:
            return "I found relevant documents but couldn't extract a clear answer."
    
    def get_model_info(self):
        """Get information about the active model"""
        return {
            "ollama_available": self.ollama_available,
            "active_model": self.active_model,
            "available_models": self.models if hasattr(self, 'models') else []
        }