"""LLM Orchestrator - runs multiple LLMs in parallel."""

import asyncio
import concurrent.futures
from dataclasses import dataclass
from typing import Callable

from app.services.llm_base import BaseLLMService, LLMResponse
from app.services.gemini_service import GeminiService
from app.services.kimi_service import KimiService
from app.services.deepseek_service import DeepSeekService
from app.utils.config import Config


@dataclass
class OrchestratorResult:
    """Result from running all LLMs."""
    gemini: LLMResponse | None = None
    kimi: LLMResponse | None = None
    deepseek: LLMResponse | None = None

    def to_dict(self) -> dict:
        """Convert to dictionary for easier access."""
        return {
            "Gemini": self.gemini,
            "Kimi": self.kimi,
            "DeepSeek": self.deepseek
        }

    def get_successful_responses(self) -> list[LLMResponse]:
        """Get all successful (non-error) responses."""
        responses = []
        for response in [self.gemini, self.kimi, self.deepseek]:
            if response and not response.error:
                responses.append(response)
        return responses

    def get_fastest_response(self) -> LLMResponse | None:
        """Get the fastest successful response."""
        successful = self.get_successful_responses()
        if not successful:
            return None
        return min(successful, key=lambda r: r.response_time)


class LLMOrchestrator:
    """Orchestrates multiple LLM services to run in parallel."""

    def __init__(self):
        self.services: dict[str, BaseLLMService] = {}
        self._initialized = False

    def initialize(self) -> dict[str, bool]:
        """Initialize all LLM services. Returns status dict."""
        config = Config()

        # Initialize each service
        status = {}

        # Gemini
        if config.GEMINI_API_KEY:
            self.services["gemini"] = GeminiService(config.GEMINI_API_KEY)
            status["gemini"] = self.services["gemini"].initialize()
        else:
            status["gemini"] = False

        # Kimi
        if config.KIMI_API_KEY:
            self.services["kimi"] = KimiService(config.KIMI_API_KEY)
            status["kimi"] = self.services["kimi"].initialize()
        else:
            status["kimi"] = False

        # DeepSeek
        if config.DEEPSEEK_API_KEY:
            self.services["deepseek"] = DeepSeekService(config.DEEPSEEK_API_KEY)
            status["deepseek"] = self.services["deepseek"].initialize()
        else:
            status["deepseek"] = False

        self._initialized = True
        return status

    def _run_single_llm(self, service_name: str, query: str,
                        context_chunks: list[str],
                        conversation_history: list[dict] = None) -> LLMResponse:
        """Run a single LLM and return its response."""
        if service_name not in self.services:
            return LLMResponse(
                model_name=service_name,
                response_text="",
                response_time=0,
                error=f"Service {service_name} not initialized"
            )

        service = self.services[service_name]
        return service.generate_with_context(
            user_query=query,
            context_chunks=context_chunks,
            conversation_history=conversation_history
        )

    def query_all_parallel(self, query: str, context_chunks: list[str],
                           conversation_history: list[dict] = None,
                           callback: Callable[[str, LLMResponse], None] = None) -> OrchestratorResult:
        """
        Query all LLMs in parallel and return combined results.

        Args:
            query: The user's question
            context_chunks: Retrieved context from vector DB
            conversation_history: Previous conversation turns
            callback: Optional callback called when each LLM responds

        Returns:
            OrchestratorResult with all responses
        """
        if not self._initialized:
            self.initialize()

        result = OrchestratorResult()

        # Use ThreadPoolExecutor for parallel execution
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            # Submit all tasks
            futures = {}

            if "gemini" in self.services:
                futures["gemini"] = executor.submit(
                    self._run_single_llm, "gemini", query, context_chunks, conversation_history
                )

            if "kimi" in self.services:
                futures["kimi"] = executor.submit(
                    self._run_single_llm, "kimi", query, context_chunks, conversation_history
                )

            if "deepseek" in self.services:
                futures["deepseek"] = executor.submit(
                    self._run_single_llm, "deepseek", query, context_chunks, conversation_history
                )

            # Collect results as they complete
            for future in concurrent.futures.as_completed(futures.values()):
                # Find which service this future belongs to
                service_name = None
                for name, f in futures.items():
                    if f == future:
                        service_name = name
                        break

                try:
                    response = future.result()

                    # Store result
                    if service_name == "gemini":
                        result.gemini = response
                    elif service_name == "kimi":
                        result.kimi = response
                    elif service_name == "deepseek":
                        result.deepseek = response

                    # Call callback if provided
                    if callback and service_name:
                        callback(service_name, response)

                except Exception as e:
                    error_response = LLMResponse(
                        model_name=service_name or "unknown",
                        response_text="",
                        response_time=0,
                        error=str(e)
                    )

                    if service_name == "gemini":
                        result.gemini = error_response
                    elif service_name == "kimi":
                        result.kimi = error_response
                    elif service_name == "deepseek":
                        result.deepseek = error_response

                    if callback and service_name:
                        callback(service_name, error_response)

        return result

    def query_single(self, service_name: str, query: str, context_chunks: list[str],
                     conversation_history: list[dict] = None) -> LLMResponse:
        """Query a single specific LLM."""
        if not self._initialized:
            self.initialize()

        return self._run_single_llm(service_name, query, context_chunks, conversation_history)


# Global orchestrator instance
_orchestrator: LLMOrchestrator | None = None


def get_orchestrator() -> LLMOrchestrator:
    """Get or create the global orchestrator instance."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = LLMOrchestrator()
    return _orchestrator
