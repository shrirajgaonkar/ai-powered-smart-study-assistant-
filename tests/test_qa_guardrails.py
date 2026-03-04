import pytest
from app.services.qa_service import answer_question
from app.models import QARequest

@pytest.mark.asyncio
async def test_qa_service_mocked(mock_openai_generate, mock_openai_embed):
    req = QARequest(question="What is the capital of France?", provider="openai", router_mode=False)
    
    mock_openai_generate.return_value = "1) Paris is the capital.\n2) Explanation: Based on notes.\n3) Sources: [chunk_x]"
    
    response = await answer_question(req)
    
    assert response.provider_used == "OpenAIProvider"
    assert "Paris" in response.answer
