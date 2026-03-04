from app.rag.mmr import maximal_marginal_relevance

def test_mmr_logic():
    query_emb = [1.0, 0.0]
    
    doc_embs = [
        [1.0, 0.0],
        [0.9, 0.1],
        [0.5, 0.8]
    ]
    documents = [{"id": 0}, {"id": 1}, {"id": 2}]
    
    selected = maximal_marginal_relevance(query_emb, doc_embs, documents, lambda_mult=0.5, k=2)
    
    assert len(selected) == 2
    assert selected[0]["id"] == 0
    assert selected[1]["id"] == 2
