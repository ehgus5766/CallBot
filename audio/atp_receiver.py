# audio/rtp_receiver.py
import audioop
import numpy as np
import soundfile as sf
from scipy.signal import resample

class RTPAudioDecoder:
    def __init__(self):
        self.sample_rate_in = 8000
        self.sample_rate_out = 16000

    def decode(self, payload: bytes) -> np.ndarray:
        # μ-law → PCM16
        pcm16 = audioop.ulaw2lin(payload, 2)

        audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32)
        audio /= 32768.0

        # 8k → 16k
        audio = resample(audio, len(audio) * 2)
        return audio
