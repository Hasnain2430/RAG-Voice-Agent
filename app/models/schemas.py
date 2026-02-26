"""Data models for the Voice Agent application."""

from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime


@dataclass
class LLMResponse:
    """Response from an LLM model."""

    model_name: str
    content: str
    time_taken: float  # in seconds
    success: bool = True
    error_message: Optional[str] = None
    audio_path: Optional[str] = None


@dataclass
class QueryResult:
    """Result of a complete query including all LLM responses."""

    query_text: str
    timestamp: datetime
    gemini_response: Optional[LLMResponse] = None
    kimi_response: Optional[LLMResponse] = None
    deepseek_response: Optional[LLMResponse] = None
    retrieved_context: str = ""


@dataclass
class ConversationTurn:
    """A single turn in the conversation."""

    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    model: Optional[str] = None  # For assistant responses


@dataclass
class ChunkMetadata:
    """Metadata for a text chunk."""

    source_url: str
    section: str
    title: str
    chunk_index: int


@dataclass
class TextChunk:
    """A chunk of text with its metadata."""

    text: str
    metadata: ChunkMetadata
    embedding: Optional[list[float]] = None
