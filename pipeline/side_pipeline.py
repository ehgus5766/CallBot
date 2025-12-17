# pipeline/side_pipeline.py
import asyncio

class SidePipeline:
    def __init__(self, translator):
        self.translator = translator

    async def process(self, audio_chunk):
        loop = asyncio.get_running_loop()
        text_en = await loop.run_in_executor(
            None,
            self.translator.translate,
            audio_chunk
        )
        return text_en
