# test_llm_tts.py
import asyncio
import sounddevice as sd
from llm.openai_llm import LLMEngine
from tts.openai_tts import OpenAITTS
from session.session_state import SessionState

llm = LLMEngine()
tts = OpenAITTS()
session = SessionState()

async def test():
    session.add_user("지금 날씨가 어떤지 간단히 말해줘.")

    async for token in llm.stream_response(session.messages()):
        print(token, end="", flush=True)
        async for pcm in tts.synthesize(token):
            sd.play(
                pcm,
                samplerate=24000,  # OpenAI TTS 기본
                blocking=False
            )

    await asyncio.sleep(2)

asyncio.run(test())
