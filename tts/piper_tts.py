# callbot/tts/piper_tts.py
import asyncio
import numpy as np
from piper.voice import PiperVoice


class PiperTTS:
    def __init__(self, model_path: str):
        print("MODEL PATH =", repr(model_path))
        self.voice = PiperVoice.load(model_path)

    async def synthesize(self, text: str):
        if not text.strip():
            return

        # Piper Python API는 wav 파일을 만들지 않는다
        # audio는 np.ndarray (int16)
        audio = self.voice.synthesize(text)

        # float32 변환
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # Piper 기본 샘플레이트
        sr = 22050

        # 100ms 단위 chunking
        chunk_size = sr // 10

        for i in range(0, len(audio), chunk_size):
            yield audio[i:i + chunk_size]
            await asyncio.sleep(0)
