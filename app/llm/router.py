from app.llm.openai_client import OpenAIProvider
from app.llm.anthropic_client import AnthropicProvider

class LLMRouter:
    def __init__(self):
        self.openai = OpenAIProvider()
        self.anthropic = AnthropicProvider()

    def get_provider(self, task_type: str, input_length: int, requested_provider: str, router_mode: bool):
        if not router_mode:
            return self.anthropic if requested_provider == "anthropic" else self.openai
            
        if task_type == "summarize" and input_length > 10000:
            return self.anthropic
            
        if task_type == "qa" and input_length < 5000:
            return self.openai
            
        return self.openai
