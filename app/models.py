from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Dict, Any


class IngestTextRequest(BaseModel):
    title: str
    text: str
    tags: List[str] = Field(default_factory=list)


class SummarizeRequest(BaseModel):
    doc_ids: List[str]
    mode: Literal["quick", "detailed", "terms"]
    provider: Literal["openai", "anthropic"] = "openai"
    router_mode: bool = True


class QARequest(BaseModel):
    question: str
    doc_ids: Optional[List[str]] = None
    tags: Optional[List[str]] = None
    provider: Literal["openai", "anthropic"] = "openai"
    router_mode: bool = True
    top_k: int = 5


class QuizRequest(BaseModel):
    doc_ids: Optional[List[str]] = None
    tags: Optional[List[str]] = None
    num_questions: int = 5
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    types: List[Literal["mcq", "tf", "short"]] = Field(default_factory=lambda: ["mcq"])
    provider: Literal["openai", "anthropic"] = "openai"
    router_mode: bool = True


class ChunkInfo(BaseModel):
    chunk_id: str
    title: str
    score: float


class SummarizeResponse(BaseModel):
    summary: str
    used_chunks: List[ChunkInfo]
    provider_used: str


class QAResponse(BaseModel):
    answer: str
    sources: List[ChunkInfo]
    provider_used: str


class QuizResponse(BaseModel):
    quiz: Dict[str, Any]
    provider_used: str