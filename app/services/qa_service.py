from app.models import QARequest, QAResponse, ChunkInfo
from app.rag.retrieval import retrieve_chunks
from app.llm.router import LLMRouter

async def answer_question(req: QARequest) -> QAResponse:
    chunks = await retrieve_chunks(
        query=req.question,
        top_k=req.top_k,
        doc_ids=req.doc_ids,
        tags=req.tags,
        use_mmr=True
    )
    
    context = "\n\n".join([f"[{c['chunk_id']}] {c['text']}" for c in chunks])
    input_length = len(context)
    
    router = LLMRouter()
    provider = router.get_provider("qa", input_length, req.provider, req.router_mode)
    
    prompt = f"Question: {req.question}\n\nContext:\n{context}"
    system = "Answer ONLY from provided context. Cite source chunk IDs. If insufficient, reply 'Not found in your notes.' Format: 1) Direct Answer 2) Explanation 3) Sources."
    
    answer = await provider.generate_text(prompt, system_message=system)
    
    source_infos = [
        ChunkInfo(chunk_id=c["chunk_id"], title=c["metadata"].get("title", ""), score=c.get("score", 0.0))
        for c in chunks
    ]
    
    return QAResponse(
        answer=answer,
        sources=source_infos,
        provider_used=provider.__class__.__name__
    )
