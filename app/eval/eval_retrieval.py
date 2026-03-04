from app.rag.retrieval import retrieve_chunks
import asyncio

async def evaluate_hit_rate(query: str, target_chunk_id: str, k: int = 5):
    chunks = await retrieve_chunks(query, top_k=k, use_mmr=False)
    retrieved_ids = [c["chunk_id"] for c in chunks]
    hit = target_chunk_id in retrieved_ids
    print(f"Query: '{query}'")
    print(f"Target {target_chunk_id} in top {k}? {'YES' if hit else 'NO'}")
    return hit

if __name__ == "__main__":
    pass
