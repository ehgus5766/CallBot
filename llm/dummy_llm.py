# callbot/llm/dummy_llm.py
import asyncio

class DummyLLM:
    async def stream_response(self, messages):
        """
        실제 LLM 대신 고정 응답을 토큰 단위로 흘려보낸다.
        """
        response = "Hello. This is a local text to speech pipeline test."
        for ch in response:
            await asyncio.sleep(0.02)  # 토큰 지연 흉내 (20ms)
            yield ch
