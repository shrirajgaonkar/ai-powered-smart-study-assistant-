import httpx
from typing import List
import os
from app.config import settings
from app.utils.logging import get_logger

logger = get_logger(__name__)

async def get_openai_embeddings(texts: List[str]) -> List[List[float]]:
    # Simple abstraction for embeddings (tests will mock this)
    api_key = settings.openai_api_key
    if not api_key:
        logger.warning(extra_info={"msg": "No OpenAI API key found for embeddings. Using dummy."})
        # Return dummy embeddings for offline testing
        return [[0.1] * 1536 for _ in texts]
        
    url = "https://api.openai.com/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    data = {
        "input": texts,
        "model": "text-embedding-3-small"
    }
    
    async with httpx.AsyncClient() as client:
        response = await client.post(url, headers=headers, json=data, timeout=30.0)
        response.raise_for_status()
        res_json = response.json()
        
    embeddings = [item["embedding"] for item in res_json["data"]]
    return embeddings
