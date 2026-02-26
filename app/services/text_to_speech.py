"""Text-to-Speech service using Edge TTS."""

import asyncio
import tempfile
import os
from pathlib import Path
from dataclasses import dataclass
import edge_tts

from app.utils.config import Config


@dataclass
class TTSResult:
    """Result from text-to-speech conversion."""
    audio_path: str | None = None
    audio_data: bytes | None = None
    duration: float | None = None
    error: str | None = None


# Available voices (subset of Edge TTS voices)
AVAILABLE_VOICES = {
    "en-US-AriaNeural": "Aria (US Female)",
    "en-US-GuyNeural": "Guy (US Male)",
    "en-US-JennyNeural": "Jenny (US Female)",
    "en-GB-SoniaNeural": "Sonia (UK Female)",
    "en-GB-RyanNeural": "Ryan (UK Male)",
    "en-AU-NatashaNeural": "Natasha (AU Female)",
    "en-IN-NeerjaNeural": "Neerja (IN Female)",
}


class TextToSpeechService:
    """Service for converting text to speech using Edge TTS."""

    def __init__(self):
        self.config = Config()
        self.voice = self.config.TTS_VOICE
        self._temp_dir = tempfile.mkdtemp()

    def set_voice(self, voice: str):
        """Set the TTS voice."""
        if voice in AVAILABLE_VOICES:
            self.voice = voice
        else:
            print(f"Voice {voice} not available. Using default.")

    async def _synthesize_async(self, text: str, output_path: str) -> bool:
        """Async method to synthesize speech."""
        try:
            communicate = edge_tts.Communicate(text, self.voice)
            await communicate.save(output_path)
            return True
        except Exception as e:
            print(f"TTS synthesis error: {e}")
            return False

    def synthesize(self, text: str, output_path: str = None) -> TTSResult:
        """
        Convert text to speech.

        Args:
            text: Text to convert to speech
            output_path: Optional path to save audio file

        Returns:
            TTSResult with audio file path or data
        """
        if not text or not text.strip():
            return TTSResult(error="Empty text provided")

        try:
            # Generate unique filename if not provided
            if output_path is None:
                output_path = os.path.join(
                    self._temp_dir,
                    f"tts_{hash(text) % 10000}.mp3"
                )

            # Run async synthesis
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                success = loop.run_until_complete(
                    self._synthesize_async(text, output_path)
                )
            finally:
                loop.close()

            if not success:
                return TTSResult(error="Failed to synthesize speech")

            # Read audio data
            with open(output_path, "rb") as f:
                audio_data = f.read()

            return TTSResult(
                audio_path=output_path,
                audio_data=audio_data
            )

        except Exception as e:
            return TTSResult(error=str(e))

    def synthesize_to_bytes(self, text: str) -> TTSResult:
        """
        Convert text to speech and return audio bytes.

        Args:
            text: Text to convert to speech

        Returns:
            TTSResult with audio data as bytes
        """
        result = self.synthesize(text)

        # Clean up temp file after reading
        if result.audio_path and os.path.exists(result.audio_path):
            try:
                os.remove(result.audio_path)
                result.audio_path = None
            except:
                pass

        return result

    def get_available_voices(self) -> dict[str, str]:
        """Get dictionary of available voices."""
        return AVAILABLE_VOICES.copy()

    def cleanup(self):
        """Clean up temporary files."""
        try:
            import shutil
            shutil.rmtree(self._temp_dir, ignore_errors=True)
        except:
            pass


# Global instance
_tts_service: TextToSpeechService | None = None


def get_tts_service() -> TextToSpeechService:
    """Get or create the global TTS service instance."""
    global _tts_service
    if _tts_service is None:
        _tts_service = TextToSpeechService()
    return _tts_service
