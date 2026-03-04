import json
from app.models import QuizRequest, QuizResponse
from app.rag.retrieval import retrieve_chunks
from app.llm.router import LLMRouter
from app.utils.logging import get_logger

logger = get_logger(__name__)

async def generate_quiz(req: QuizRequest) -> QuizResponse:
    chunks = await retrieve_chunks(
        query=f"Generate a {req.difficulty} quiz",
        top_k=15,
        doc_ids=req.doc_ids,
        tags=req.tags,
        use_mmr=True
    )
    
    context = "\n\n".join([f"[{c['chunk_id']}] {c['text']}" for c in chunks])
    input_length = len(context)
    
    router = LLMRouter()
    provider = router.get_provider("quiz", input_length, req.provider, req.router_mode)
    
    prompt = f"Context:\n{context}\n\nGenerate {req.num_questions} questions of difficulty '{req.difficulty}' and types {req.types}. Each question must include 'source_chunk_ids'."
    system = "Output strictly valid JSON conforming to a quiz schema with an array of 'questions'. Do not use markdown blocks."
    
    response_text = await provider.generate_text(prompt, system_message=system, json_mode=True)
    
    try:
        if response_text.startswith("```json"):
            response_text = response_text.split("```json")[-1].split("```")[0].strip()
        elif response_text.startswith("```"):
            response_text = response_text.split("```")[-1].split("```")[0].strip()
            
        quiz_data = json.loads(response_text)
    except json.JSONDecodeError:
        logger.warning(extra_info={"msg": "JSON parse failed, attempting repair."})
        repair_prompt = f"Fix this invalid JSON to be strictly valid:\n{response_text}"
        response_text = await provider.generate_text(repair_prompt, system_message="Output ONLY valid JSON.", json_mode=True)
        try:
            quiz_data = json.loads(response_text)
        except:
            quiz_data = {"error": "Failed to generate valid JSON quiz."}
            
    return QuizResponse(
        quiz=quiz_data,
        provider_used=provider.__class__.__name__
    )
