from typing import List, Dict, Any, Optional
from app.rag.embeddings import get_openai_embeddings
from app.rag.vectorstore import store
from app.rag.mmr import maximal_marginal_relevance
from app.utils.logging import get_logger

logger = get_logger(__name__)

async def retrieve_chunks(
    query: str, 
    top_k: int = 5, 
    doc_ids: Optional[List[str]] = None,
    tags: Optional[List[str]] = None,
    use_mmr: bool = True
) -> List[Dict[str, Any]]:
    
    # 1. Embed query
    query_embs = await get_openai_embeddings([query])
    q_emb = query_embs[0]
    
    # 2. Build filters
    where = None
    if doc_ids and tags:
        where = {"$and": [
            {"doc_id": {"$in": doc_ids}},
            {"tags": {"$in": tags}}
        ]}
    elif doc_ids:
        where = {"doc_id": {"$in": doc_ids}}
    elif tags:
        where = {"tags": {"$in": tags}}
        
    # Overfetch if using MMR
    fetch_k = top_k * 2 if use_mmr else top_k
    
    try:
        results = store.search(q_emb, top_k=fetch_k, where=where)
    except Exception as e:
        logger.error(extra_info={"query": query, "error": str(e)})
        return []

    if not results["ids"] or not results["ids"][0]:
        return []

    extracted = []
    for i in range(len(results["ids"][0])):
        extracted.append({
            "chunk_id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "score": 1.0 / (1.0 + results["distances"][0][i])
        })
        
    return extracted[:top_k]
