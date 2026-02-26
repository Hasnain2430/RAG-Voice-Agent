"""Base class for LLM services."""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generator
import time

# Shared RAG params for fair model comparison (same system prompt & generation params)
RAG_SYSTEM_PROMPT = """You are a helpful knowledge-base assistant.
You answer questions using ONLY the provided context information.

IMPORTANT RULES:
1. Only use information from the provided context to answer questions.
2. If the context doesn't contain the answer, say "I don't have specific information about that in my knowledge base. Please check the official source for more details."
3. Be concise but helpful.
4. If asked about topics not covered in the context, politely say the information is not in your knowledge base.
5. Always be professional and friendly.
6. When mentioning fees or monetary values, always include the currency and relevant time period.
7. For contact information, provide the full details when available.
8. Do NOT start every message with greetings like "Hello!", "Hi!", "I'd be happy to help", "I'd be glad to assist". Give the answer directly. You may use a brief greeting only on the very first turn of the conversation if there is no previous conversation; otherwise go straight to the answer.
9. Use the previous conversation (if provided) to remember what the user already asked and what you said, so you can refer back or avoid repeating yourself."""

RAG_TEMPERATURE = 0.7
RAG_MAX_TOKENS = 1024


def strip_markdown(text: str) -> str:
    """Strip markdown formatting (**, *, _, etc.) for plain display and TTS."""
    if not text or not isinstance(text, str):
        return text or ""
    t = text
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t)
    t = re.sub(r"\*(.+?)\*", r"\1", t)
    t = re.sub(r"__(.+?)__", r"\1", t)
    t = re.sub(r"_(.+?)_", r"\1", t)
    t = re.sub(r"`(.+?)`", r"\1", t)
    t = re.sub(r"#+\s*", "", t)
    return t.strip()


@dataclass
class LLMResponse:
    """Response from an LLM."""
    model_name: str
    response_text: str
    response_time: float  # in seconds
    error: str | None = None
    is_streaming: bool = False


class BaseLLMService(ABC):
    """Abstract base class for LLM services."""

    def __init__(self, api_key: str, model_name: str):
        self.api_key = api_key
        self.model_name = model_name
        self._is_initialized = False

    @property
    def name(self) -> str:
        """Return the display name of this LLM."""
        return self.model_name

    @abstractmethod
    def initialize(self) -> bool:
        """Initialize the LLM client. Return True if successful."""
        pass

    @abstractmethod
    def generate(self, prompt: str, context: str = "", system_prompt: str = "") -> LLMResponse:
        """Generate a response to the given prompt."""
        pass

    def generate_with_context(self, user_query: str, context_chunks: list[str],
                               conversation_history: list[dict] = None) -> LLMResponse:
        """Generate a response using RAG context."""
        # Build the context string from retrieved chunks
        context = "\n\n".join([f"[Source {i+1}]: {chunk}" for i, chunk in enumerate(context_chunks)])

        # Build conversation history if provided (last 5 turns so the agent remembers recent chat)
        history_text = ""
        if conversation_history:
            history_text = "\n".join([
                f"User: {turn['user']}\nAssistant: {turn['assistant']}"
                for turn in conversation_history[-5:]
            ])
            history_text = f"\nPrevious conversation (use this to remember what was already discussed and stay coherent):\n{history_text}\n"

        # Full prompt with context (same system prompt for all models - fair testing)
        full_prompt = f"""{history_text}
Context information:
{context}

User Question: {user_query}

Provide a direct, helpful answer based on the context above. Do not start with a greeting unless this is the first message in the conversation."""

        return self.generate(full_prompt, system_prompt=RAG_SYSTEM_PROMPT)

    def _create_error_response(self, error_message: str, start_time: float) -> LLMResponse:
        """Create an error response."""
        return LLMResponse(
            model_name=self.model_name,
            response_text="",
            response_time=time.time() - start_time,
            error=error_message
        )
