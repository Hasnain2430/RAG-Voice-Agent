"""Configuration management for the Voice Agent application."""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(override=True)


def get_secret(key: str, default: str = "") -> str:
    """Get a secret from Streamlit secrets or environment variables."""
    # First try Streamlit secrets (for Streamlit Cloud)
    try:
        import streamlit as st
        if hasattr(st, 'secrets') and key in st.secrets:
            return st.secrets[key]
    except:
        pass

    # Fall back to environment variables
    return os.getenv(key, default)


class Config:
    """Application configuration loaded from environment variables or Streamlit secrets."""

    # Pinecone
    PINECONE_API_KEY: str = get_secret("PINECONE_API_KEY", "")
    PINECONE_INDEX_NAME: str = get_secret("PINECONE_INDEX_NAME", "knowledge-base")

    # LLM API Keys (stripped so pasted keys with newlines/spaces work)
    GEMINI_API_KEY: str = get_secret("GEMINI_API_KEY", "").strip()
    KIMI_API_KEY: str = get_secret("KIMI_API_KEY", "").strip()
    DEEPSEEK_API_KEY: str = get_secret("DEEPSEEK_API_KEY", "").strip()

    # Embedding model
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384

    # RAG settings
    TOP_K_RESULTS: int = 5
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50

    # TTS settings
    TTS_VOICE: str = "en-US-AriaNeural"

    # Whisper settings
    WHISPER_MODEL: str = "base"

    @classmethod
    def validate(cls) -> dict[str, bool]:
        """Validate that all required API keys are set."""
        return {
            "pinecone": bool(cls.PINECONE_API_KEY),
            "gemini": bool(cls.GEMINI_API_KEY),
            "kimi": bool(cls.KIMI_API_KEY),
            "deepseek": bool(cls.DEEPSEEK_API_KEY),
        }

    @classmethod
    def get_missing_keys(cls) -> list[str]:
        """Return list of missing API keys."""
        validation = cls.validate()
        return [key for key, is_set in validation.items() if not is_set]
