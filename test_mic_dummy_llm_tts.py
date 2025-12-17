import asyncio
import sounddevice as sd

from audio.vad_recorder import VADRecorder
from asr.m4t_asr import M4TASR
from llm.dummy_llm import DummyLLM
from tts.edge_tts_sync import EdgeTTSSync
from session.session_state import SessionState

vad = VADRecorder(device=1)
asr = M4TASR()
llm = DummyLLM()
tts = EdgeTTSSync()
session = SessionState()

async def conversation_loop():
    while True:
        audio_np = await asyncio.to_thread(vad.record_until_silence)
        if audio_np is None:
            continue

        print("[VAD 반환 완료]")

        # 1️⃣ ASR
        user_text = asr.transcribe(audio_np)
        print("[ASR]", user_text)

        if not user_text:
            continue

        session.add_user(user_text)

        # 2️⃣ Dummy LLM
        buffer = ""
        async for token in llm.stream_response(session.messages()):
            print(token, end="", flush=True)
            buffer += token

        print("\n[TTS start]")

        # 3️⃣ TTS
        audio_out, sr = await asyncio.to_thread(tts.synthesize, buffer)
        sd.play(audio_out, sr)
        sd.wait()

        print("\n[다음 턴]")

asyncio.run(conversation_loop())
