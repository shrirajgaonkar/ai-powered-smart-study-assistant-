import httpx
from typing import List, Optional
from app.config import settings
from app.llm.base import BaseProvider
from app.utils.logging import get_logger

logger = get_logger(__name__)

class OpenAIProvider(BaseProvider):
    def __init__(self):
        self.api_key = settings.openai_api_key
        self.base_url = "https://api.openai.com/v1"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

    async def generate_text(self, prompt: str, system_message: Optional[str] = None, json_mode: bool = False) -> str:
        if not self.api_key:
            return '{"error": "mock_openai_response"}' if json_mode else "Mock OpenAI Response"
            
        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": prompt})

        data = {
            "model": "gpt-4-turbo-preview",
            "messages": messages,
            "temperature": 0.0 if json_mode else 0.2
        }
        
        if json_mode:
            data["response_format"] = {"type": "json_object"}

        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json=data,
                timeout=60.0
            )
            response.raise_for_status()
            res_json = response.json()
            return res_json["choices"][0]["message"]["content"]

    async def embed_text(self, texts: List[str]) -> List[List[float]]:
        if not self.api_key:
            return [[0.1] * 1536 for _ in texts]
            
        data = {
            "input": texts,
            "model": "text-embedding-3-small"
        }
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/embeddings",
                headers=self.headers,
                json=data,
                timeout=30.0
            )
            response.raise_for_status()
            res_json = response.json()
            return [item["embedding"] for item in res_json["data"]]
