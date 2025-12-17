import asyncio
import sounddevice as sd

from llm.dummy_llm import DummyLLM
from tts.edge_tts import EdgeTTS
from session.session_state import SessionState
from callbot.asr.m4t_asr import M4TASR

asr = M4TASR()

llm = DummyLLM()
tts = EdgeTTS()
session = SessionState()

async def test():
    session.add_user("dummy")

    buffer = ""
    async for token in llm.stream_response(session.messages()):
        print(token, end="", flush=True)
        buffer += token

    print("\n[TTS start]")

    async for audio, sr in tts.synthesize(buffer):
        sd.play(audio, samplerate=sr, blocking=True)

asyncio.run(test())
