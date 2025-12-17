#runner/realtime_loop.py
import asyncio
import sounddevice as sd

from audio.vad_recorder import VADRecorder
from pipeline.main_pipeline import MainPipeline
from session.session_state import SessionState

from asr.m4t_asr import M4TASR
from llm.openai_llm import OpenAILLM
from tts.edge_tts_sync import EdgeTTSSync

vad = VADRecorder(device=1)
asr = M4TASR()
llm = OpenAILLM()
tts = EdgeTTSSync()

pipeline = MainPipeline(asr, llm, tts)
session = SessionState()

async def realtime_loop():
    while True:
        audio_np = await asyncio.to_thread(vad.record_until_silence)
        if audio_np is None:
            continue

        async for pcm, sr in pipeline.handle_utterance(audio_np, session):
            sd.play(pcm, sr)
            sd.wait()

asyncio.run(realtime_loop())
