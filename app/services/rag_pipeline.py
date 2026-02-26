"""RAG Pipeline - combines retrieval and LLM generation."""

from dataclasses import dataclass, field
from typing import Callable
import time

from app.services.retrieval_service import RetrievalService, get_retrieval_service
from app.services.llm_orchestrator import LLMOrchestrator, OrchestratorResult, get_orchestrator
from app.services.llm_base import LLMResponse


@dataclass
class RAGResponse:
    """Complete response from the RAG pipeline."""
    query: str
    context_chunks: list[str]
    context_metadata: list[dict]
    llm_responses: OrchestratorResult
    retrieval_time: float
    total_time: float


@dataclass
class ConversationMemory:
    """Manages conversation history for context (agent remembers recent chat)."""
    turns: list[dict] = field(default_factory=list)
    max_turns: int = 6

    def add_turn(self, user_query: str, assistant_response: str):
        """Add a conversation turn."""
        self.turns.append({
            "user": user_query,
            "assistant": assistant_response
        })
        # Keep only the last max_turns
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns:]

    def get_history(self) -> list[dict]:
        """Get conversation history."""
        return self.turns.copy()

    def clear(self):
        """Clear conversation history."""
        self.turns = []


class RAGPipeline:
    """
    Complete RAG pipeline that:
    1. Retrieves relevant context from Pinecone
    2. Queries multiple LLMs in parallel
    3. Returns aggregated results
    """

    def __init__(self):
        self.retrieval_service: RetrievalService | None = None
        self.llm_orchestrator: LLMOrchestrator | None = None
        self.conversation_memory = ConversationMemory()
        self._initialized = False

    def initialize(self) -> dict[str, bool]:
        """Initialize all components."""
        status = {}

        # Initialize retrieval service
        print("Initializing retrieval service...")
        self.retrieval_service = get_retrieval_service()
        status["retrieval"] = self.retrieval_service.initialize()

        # Initialize LLM orchestrator
        print("Initializing LLM orchestrator...")
        self.llm_orchestrator = get_orchestrator()
        llm_status = self.llm_orchestrator.initialize()
        status.update(llm_status)

        self._initialized = True
        return status

    def query(self, user_query: str,
              top_k: int = 5,
              use_conversation_memory: bool = True,
              callback: Callable[[str, LLMResponse], None] = None) -> RAGResponse:
        """
        Execute a RAG query.

        Args:
            user_query: The user's question
            top_k: Number of context chunks to retrieve
            use_conversation_memory: Whether to include conversation history
            callback: Optional callback for real-time LLM updates

        Returns:
            RAGResponse with all results
        """
        if not self._initialized:
            self.initialize()

        start_time = time.time()

        # Step 1: Retrieve relevant context
        retrieval_start = time.time()
        chunks, metadata = self.retrieval_service.retrieve_with_context(
            query=user_query,
            top_k=top_k,
            min_score=0.25  # Lower threshold to get more context
        )
        retrieval_time = time.time() - retrieval_start

        print(f"Retrieved {len(chunks)} relevant chunks in {retrieval_time:.2f}s")

        # Step 2: Get conversation history if enabled
        conversation_history = None
        if use_conversation_memory:
            conversation_history = self.conversation_memory.get_history()

        # Step 3: Query LLMs in parallel
        llm_responses = self.llm_orchestrator.query_all_parallel(
            query=user_query,
            context_chunks=chunks,
            conversation_history=conversation_history,
            callback=callback
        )

        total_time = time.time() - start_time

        # Step 4: Update conversation memory with the best response
        best_response = llm_responses.get_fastest_response()
        if best_response and not best_response.error:
            self.conversation_memory.add_turn(user_query, best_response.response_text)

        return RAGResponse(
            query=user_query,
            context_chunks=chunks,
            context_metadata=metadata,
            llm_responses=llm_responses,
            retrieval_time=retrieval_time,
            total_time=total_time
        )

    def query_single_llm(self, user_query: str, llm_name: str,
                         top_k: int = 5,
                         use_conversation_memory: bool = True) -> tuple[LLMResponse, list[str]]:
        """
        Query a single specific LLM.

        Args:
            user_query: The user's question
            llm_name: Name of the LLM to use ("gemini", "kimi", or "deepseek")
            top_k: Number of context chunks to retrieve
            use_conversation_memory: Whether to include conversation history

        Returns:
            Tuple of (LLMResponse, context_chunks)
        """
        if not self._initialized:
            self.initialize()

        # Retrieve context
        chunks, _ = self.retrieval_service.retrieve_with_context(
            query=user_query,
            top_k=top_k
        )

        # Get conversation history
        conversation_history = None
        if use_conversation_memory:
            conversation_history = self.conversation_memory.get_history()

        # Query single LLM
        response = self.llm_orchestrator.query_single(
            service_name=llm_name.lower(),
            query=user_query,
            context_chunks=chunks,
            conversation_history=conversation_history
        )

        # Update memory
        if not response.error:
            self.conversation_memory.add_turn(user_query, response.response_text)

        return response, chunks

    def clear_memory(self):
        """Clear conversation memory."""
        self.conversation_memory.clear()

    def get_memory(self) -> list[dict]:
        """Get current conversation memory."""
        return self.conversation_memory.get_history()


# Global RAG pipeline instance
_rag_pipeline: RAGPipeline | None = None


def get_rag_pipeline() -> RAGPipeline:
    """Get or create the global RAG pipeline instance."""
    global _rag_pipeline
    if _rag_pipeline is None:
        _rag_pipeline = RAGPipeline()
    return _rag_pipeline
