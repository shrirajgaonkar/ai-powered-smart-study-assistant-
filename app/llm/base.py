from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional

class BaseProvider(ABC):
    @abstractmethod
    async def generate_text(self, prompt: str, system_message: Optional[str] = None, json_mode: bool = False) -> str:
        pass

    @abstractmethod
    async def embed_text(self, texts: List[str]) -> List[List[float]]:
        pass
