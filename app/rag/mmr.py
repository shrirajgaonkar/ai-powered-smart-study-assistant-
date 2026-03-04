import numpy as np
from typing import List, Dict, Any

def maximal_marginal_relevance(
    query_embedding: List[float],
    doc_embeddings: List[List[float]],
    documents: List[Dict[str, Any]],
    lambda_mult: float = 0.5,
    k: int = 5
) -> List[Dict[str, Any]]:
    if not documents:
        return []
        
    query_emb = np.array(query_embedding)
    doc_embs = np.array(doc_embeddings)
    
    # Cosine similarity to query
    sim_scores = np.dot(doc_embs, query_emb) / (np.linalg.norm(doc_embs, axis=1) * np.linalg.norm(query_emb))
    
    selected = []
    selected_embs = []
    unselected = list(range(len(documents)))
    
    # Select first doc
    first_idx = int(np.argmax(sim_scores))
    selected.append(documents[first_idx])
    selected_embs.append(doc_embs[first_idx])
    unselected.remove(first_idx)
    
    while len(selected) < min(k, len(documents)) and unselected:
        best_score = -float("inf")
        best_idx = -1
        
        for idx in unselected:
            # Similarity to query
            sim_to_query = sim_scores[idx]
            
            # Max similarity to already selected docs
            sim_to_selected = max([
                np.dot(doc_embs[idx], sel_emb) / (np.linalg.norm(doc_embs[idx]) * np.linalg.norm(sel_emb))
                for sel_emb in selected_embs
            ])
            
            # MMR Score
            mmr_score = lambda_mult * sim_to_query - (1 - lambda_mult) * sim_to_selected
            
            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx
                
        selected.append(documents[best_idx])
        selected_embs.append(doc_embs[best_idx])
        unselected.remove(best_idx)
        
    return selected
