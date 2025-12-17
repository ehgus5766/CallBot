# llm/openai_llm.py
from openai import AsyncOpenAI

client = AsyncOpenAI()

class LLMEngine:
    async def stream_response(self, messages):
        stream = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            stream=True,
            temperature=0.2,
            max_tokens=80
        )

        async for chunk in stream:
            delta = chunk.choices[0].delta
            if delta and delta.content:
                yield delta.content
