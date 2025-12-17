# callbot/tts/openai_tts.py
from openai import AsyncOpenAI

client = AsyncOpenAI()

class OpenAITTS:
    async def synthesize(self, text: str):
        if not text.strip():
            return

        # ✅ 반드시 async with 사용
        async with client.audio.speech.with_streaming_response.create(
            model="gpt-4o-mini-tts",
            voice="alloy",
            input=text,
        ) as response:

            async for chunk in response.iter_bytes():
                yield chunk
