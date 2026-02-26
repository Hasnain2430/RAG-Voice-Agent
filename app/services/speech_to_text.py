"""Speech-to-Text service using OpenAI Whisper."""

import tempfile
import os
from pathlib import Path
from dataclasses import dataclass

from app.utils.config import Config


@dataclass
class TranscriptionResult:
    """Result from speech transcription."""
    text: str
    language: str | None = None
    duration: float | None = None
    error: str | None = None


class SpeechToTextService:
    """Service for converting speech to text using Whisper."""

    def __init__(self):
        self.config = Config()
        self.model = None
        self._initialized = False

    def initialize(self) -> bool:
        """Initialize the Whisper model."""
        try:
            import whisper
            print(f"Loading Whisper model: {self.config.WHISPER_MODEL}")
            self.model = whisper.load_model(self.config.WHISPER_MODEL)
            self._initialized = True
            print("Whisper model loaded successfully")
            return True
        except Exception as e:
            print(f"Failed to initialize Whisper: {e}")
            return False

    def transcribe(self, audio_data: bytes, sample_rate: int = 16000) -> TranscriptionResult:
        """
        Transcribe audio data to text.

        Args:
            audio_data: Raw audio bytes
            sample_rate: Audio sample rate (default 16000 Hz)

        Returns:
            TranscriptionResult with transcribed text
        """
        if not self._initialized:
            if not self.initialize():
                return TranscriptionResult(
                    text="",
                    error="Failed to initialize Whisper model"
                )

        try:
            import numpy as np
            import soundfile as sf
            import io

            # Convert bytes to numpy array
            audio_io = io.BytesIO(audio_data)
            audio_array, sr = sf.read(audio_io)

            # Ensure mono audio
            if len(audio_array.shape) > 1:
                audio_array = audio_array.mean(axis=1)

            # Convert to float32
            audio_array = audio_array.astype(np.float32)

            # Transcribe
            result = self.model.transcribe(
                audio_array,
                language="en",
                fp16=False  # Use FP32 for CPU
            )

            return TranscriptionResult(
                text=result["text"].strip(),
                language=result.get("language"),
                duration=result.get("duration")
            )

        except Exception as e:
            return TranscriptionResult(
                text="",
                error=str(e)
            )

    def transcribe_file(self, file_path: str) -> TranscriptionResult:
        """
        Transcribe an audio file to text.

        Args:
            file_path: Path to audio file

        Returns:
            TranscriptionResult with transcribed text
        """
        if not self._initialized:
            if not self.initialize():
                return TranscriptionResult(
                    text="",
                    error="Failed to initialize Whisper model"
                )

        try:
            result = self.model.transcribe(
                file_path,
                language="en",
                fp16=False
            )

            return TranscriptionResult(
                text=result["text"].strip(),
                language=result.get("language"),
                duration=result.get("duration")
            )

        except Exception as e:
            return TranscriptionResult(
                text="",
                error=str(e)
            )


# Global instance
_stt_service: SpeechToTextService | None = None


def get_stt_service() -> SpeechToTextService:
    """Get or create the global STT service instance."""
    global _stt_service
    if _stt_service is None:
        _stt_service = SpeechToTextService()
    return _stt_service
