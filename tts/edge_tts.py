# callbot/tts/edge_tts.py
import asyncio
import edge_tts
import soundfile as sf
import tempfile

class EdgeTTS:
    def __init__(self, voice="en-US-JennyNeural"):
        self.voice = voice

    async def synthesize(self, text: str):
        communicate = edge_tts.Communicate(text=text, voice=self.voice)

        audio_chunks = []
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_chunks.append(chunk["data"])

        audio_bytes = b"".join(audio_chunks)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_bytes)
            wav_path = f.name

        audio, sr = sf.read(wav_path, dtype="float32")


        yield audio, sr
