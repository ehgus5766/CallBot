# callbot/tts/coqui_tts.py
import asyncio
import numpy as np
from TTS.api import TTS

class CoquiTTS:
    def __init__(self):
        self.tts = TTS(
            model_name="tts_models/en/ljspeech/tacotron2-DDC",
            progress_bar=False,
            gpu=False
        )

    async def synthesize(self, text: str):
        if not text.strip():
            return

        wav = self.tts.tts(text)
        wav = np.array(wav, dtype=np.float32)

        sr = 22050
        chunk_size = sr // 10  # 100ms

        for i in range(0, len(wav), chunk_size):
            yield wav[i:i+chunk_size]
            await asyncio.sleep(0)
