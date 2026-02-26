"""DeepSeek LLM service."""

import time
from openai import OpenAI

from app.services.llm_base import BaseLLMService, LLMResponse, RAG_MAX_TOKENS, RAG_TEMPERATURE


def _user_friendly_error(exc: Exception, provider: str, dashboard_url: str) -> str:
    """Turn API errors into short, actionable messages."""
    raw = str(exc)
    err_str = raw.lower()
    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if code is None and "error code:" in err_str:
        if "429" in raw:
            code = 429
        elif "402" in raw:
            code = 402
        elif "401" in raw:
            code = 401
    if code == 402 or "insufficient balance" in err_str:
        return f"Insufficient balance. Add credits at {dashboard_url}"
    if code == 429 or "rate limit" in err_str or "quota" in err_str or "429" in raw:
        return "Rate limit or quota exceeded. Try again in a minute or check your plan."
    if code == 401 or "auth" in err_str or "invalid api" in err_str:
        return "Invalid API key. Check your key at " + dashboard_url
    return raw[:200]


class DeepSeekService(BaseLLMService):
    """Service for DeepSeek API (OpenAI-compatible)."""

    def __init__(self, api_key: str):
        super().__init__(api_key, "DeepSeek")
        self.client = None
        # DeepSeek API (OpenAI-compatible); /v1 for chat/completions
        self.base_url = "https://api.deepseek.com/v1"

    def initialize(self) -> bool:
        """Initialize the DeepSeek client."""
        try:
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
            self._is_initialized = True
            return True
        except Exception as e:
            print(f"Failed to initialize DeepSeek: {e}")
            return False

    def generate(self, prompt: str, context: str = "", system_prompt: str = "") -> LLMResponse:
        """Generate a response using DeepSeek."""
        start_time = time.time()

        if not self._is_initialized:
            if not self.initialize():
                return self._create_error_response("Failed to initialize DeepSeek", start_time)

        try:
            # Build messages
            messages = []

            if system_prompt:
                messages.append({
                    "role": "system",
                    "content": system_prompt
                })

            messages.append({
                "role": "user",
                "content": prompt
            })

            # Call DeepSeek API (using deepseek-chat model)
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=messages,
                temperature=RAG_TEMPERATURE,
                max_tokens=RAG_MAX_TOKENS,
            )

            # Extract response text
            response_text = response.choices[0].message.content

            return LLMResponse(
                model_name=self.model_name,
                response_text=response_text,
                response_time=time.time() - start_time
            )

        except Exception as e:
            msg = _user_friendly_error(e, "DeepSeek", "https://platform.deepseek.com")
            return self._create_error_response(msg, start_time)
