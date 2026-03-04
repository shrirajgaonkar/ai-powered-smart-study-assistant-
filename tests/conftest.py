import pytest
from app.main import app
from app.db import init_db
import os
from unittest.mock import patch, AsyncMock
from app.config import settings

@pytest.fixture(autouse=True)
def setup_env_and_db():
    settings.sqlite_db_path = "./storage/test_metadata.db"
    settings.chroma_persist_dir = "./storage/test_chroma"
    os.makedirs("./storage", exist_ok=True)
    init_db()
    yield
    # Cleanup logic if needed (e.g., remove test db files)

@pytest.fixture
def mock_openai_embed():
    with patch("app.rag.embeddings.get_openai_embeddings", new_callable=AsyncMock) as mock:
        mock.return_value = [[0.1] * 1536]  # Dummy embedding
        yield mock

@pytest.fixture
def mock_openai_generate():
    with patch("app.llm.openai_client.OpenAIProvider.generate_text", new_callable=AsyncMock) as mock:
        yield mock

@pytest.fixture
def mock_anthropic_generate():
    with patch("app.llm.anthropic_client.AnthropicProvider.generate_text", new_callable=AsyncMock) as mock:
        yield mock
