# test_mic_pipeline.py
import sounddevice as sd
import numpy as np
import asyncio

from asr.whisper_asr import KoreanASR
from llm.openai_llm import LLMEngine
from tts.openai_tts import OpenAITTS
from pipeline.main_pipeline import MainPipeline
from session.session_state import SessionState

asr = KoreanASR()
llm = LLMEngine()
tts = OpenAITTS()
pipeline = MainPipeline(asr, llm, tts)
session = SessionState()

def record(seconds=3, sr=16000):
    audio = sd.rec(
        int(seconds * sr),
        samplerate=sr,
        channels=1,
        dtype="float32"
    )
    sd.wait()
    return audio.flatten()

async def test():
    print("말하세요...")
    audio = record()

    async for pcm in pipeline.handle_utterance(audio, session):
        sd.play(pcm, samplerate=24000, blocking=False)

    await asyncio.sleep(3)

asyncio.run(test())
