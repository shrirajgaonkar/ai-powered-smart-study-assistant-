import chromadb
from typing import List, Dict, Any, Optional
from app.config import settings
import os

class ChromaStore:
    def __init__(self):
        os.makedirs(settings.chroma_persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self.collection = self.client.get_or_create_collection(name="study_chunks")

    def add_chunks(self, chunk_ids: List[str], embeddings: List[List[float]], documents: List[str], metadatas: List[Dict[str, Any]]):
        # Chroma requires list of primitive types for metadata
        safe_metadatas = []
        for meta in metadatas:
            safe_meta = {}
            for k, v in meta.items():
                if isinstance(v, (str, int, float, bool)):
                    safe_meta[k] = v
                elif isinstance(v, list):
                    safe_meta[k] = ",".join(map(str, v))
            safe_metadatas.append(safe_meta)
            
        self.collection.upsert(
            ids=chunk_ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=safe_metadatas
        )

    def search(self, query_embedding: List[float], top_k: int = 5, where: Optional[Dict] = None):
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"]
        )
        return results

store = ChromaStore()
