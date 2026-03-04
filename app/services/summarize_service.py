from app.models import SummarizeRequest, SummarizeResponse, ChunkInfo
from app.rag.retrieval import retrieve_chunks
from app.llm.router import LLMRouter

async def summarize_docs(req: SummarizeRequest) -> SummarizeResponse:
    chunks = await retrieve_chunks(
        query="Summarize the core concepts", 
        top_k=20, 
        doc_ids=req.doc_ids,
        use_mmr=False
    )
    
    context = "\n\n".join([f"[{c['chunk_id']}] {c['text']}" for c in chunks])
    input_length = len(context)
    
    router = LLMRouter()
    provider = router.get_provider("summarize", input_length, req.provider, req.router_mode)
    
    prompt = f"Summarize the following notes in {req.mode} mode.\n\nContext:\n{context}"
    system = "You are a summarizing assistant. Cite chunk IDs used. Do not invent details outside context."
    
    summary = await provider.generate_text(prompt, system_message=system)
    
    source_infos = [
        ChunkInfo(chunk_id=c["chunk_id"], title=c["metadata"].get("title", ""), score=c.get("score", 0.0))
        for c in chunks
    ]
    
    return SummarizeResponse(
        summary=summary,
        used_chunks=source_infos,
        provider_used=provider.__class__.__name__
    )
