# test_wav_pipeline.py
import asyncio
import soundfile as sf
import sounddevice as sd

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

async def test():
    audio, sr = sf.read("test.wav")
    assert sr == 16000

    async for pcm in pipeline.handle_utterance(audio, session):
        sd.play(pcm, samplerate=24000, blocking=False)

    await asyncio.sleep(3)

asyncio.run(test())
