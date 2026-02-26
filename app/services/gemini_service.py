"""Google Gemini LLM service."""

import time
import google.generativeai as genai
from google.generativeai.types import GenerationConfig

from app.services.llm_base import BaseLLMService, LLMResponse, RAG_MAX_TOKENS, RAG_TEMPERATURE


class GeminiService(BaseLLMService):
    """Service for Google Gemini API."""

    def __init__(self, api_key: str):
        super().__init__(api_key, "Gemini")
        self.client = None
        self.model = None

    def initialize(self) -> bool:
        """Initialize the Gemini client."""
        try:
            genai.configure(api_key=self.api_key)
            # Use gemini-flash-lite-latest for free tier (less restrictive quota)
            self.model = genai.GenerativeModel(
                model_name="gemini-flash-lite-latest",
                generation_config=GenerationConfig(
                    temperature=RAG_TEMPERATURE,
                    top_p=0.95,
                    top_k=40,
                    max_output_tokens=RAG_MAX_TOKENS,
                )
            )
            self._is_initialized = True
            return True
        except Exception as e:
            print(f"Failed to initialize Gemini: {e}")
            return False

    def generate(self, prompt: str, context: str = "", system_prompt: str = "") -> LLMResponse:
        """Generate a response using Gemini."""
        start_time = time.time()

        if not self._is_initialized:
            if not self.initialize():
                return self._create_error_response("Failed to initialize Gemini", start_time)

        try:
            # Combine system prompt and user prompt
            full_prompt = prompt
            if system_prompt:
                full_prompt = f"{system_prompt}\n\n{prompt}"

            # Generate response
            response = self.model.generate_content(full_prompt)

            # Extract text from response
            response_text = ""
            if response.parts:
                response_text = response.text
            elif response.prompt_feedback:
                # Handle blocked content
                return self._create_error_response(
                    f"Content blocked: {response.prompt_feedback}",
                    start_time
                )

            return LLMResponse(
                model_name=self.model_name,
                response_text=response_text,
                response_time=time.time() - start_time
            )

        except Exception as e:
            return self._create_error_response(str(e), start_time)
