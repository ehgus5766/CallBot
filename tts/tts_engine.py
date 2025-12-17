# tts/tts_engine.py
class TTSEngine:
    def synthesize_stream(self, text_chunk: str):
        """
        실제 구현:
        - OpenAI TTS streaming
        - 또는 Piper subprocess
        """
        yield b"...pcm bytes..."
