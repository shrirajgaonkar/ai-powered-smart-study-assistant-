import httpx
from typing import List, Optional
from app.config import settings
from app.llm.base import BaseProvider
from app.llm.openai_client import OpenAIProvider
from app.utils.logging import get_logger

logger = get_logger(__name__)

class AnthropicProvider(BaseProvider):
    def __init__(self):
        self.api_key = settings.anthropic_api_key
        self.base_url = "https://api.anthropic.com/v1"
        self.headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json"
        }
        # Fallback to OpenAI for embeddings if needed
        self.fallback_embedder = OpenAIProvider()

    async def generate_text(self, prompt: str, system_message: Optional[str] = None, json_mode: bool = False) -> str:
        if not self.api_key:
            return '{"error": "mock_anthropic_response"}' if json_mode else "Mock Anthropic Response"
            
        messages = [{"role": "user", "content": prompt}]

        data = {
            "model": "claude-3-opus-20240229",
            "max_tokens": 4096,
            "messages": messages,
            "temperature": 0.0 if json_mode else 0.2
        }
        
        if system_message:
            data["system"] = system_message

        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/messages",
                headers=self.headers,
                json=data,
                timeout=60.0
            )
            response.raise_for_status()
            res_json = response.json()
            return res_json["content"][0]["text"]

    async def embed_text(self, texts: List[str]) -> List[List[float]]:
        return await self.fallback_embedder.embed_text(texts)
