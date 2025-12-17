# audio/turn_detector.py
import numpy as np
import torch
import time

class TurnDetector:
    def __init__(self, vad, threshold=0.5, hangover_ms=300):
        self.vad = vad
        self.threshold = threshold
        self.hangover_ms = hangover_ms
        self.buffer = []
        self.last_speech_time = None

    def process(self, chunk: np.ndarray):
        tensor = torch.from_numpy(chunk).unsqueeze(0)
        prob = self.vad.is_speech(tensor)

        now = time.time() * 1000

        if prob > self.threshold:
            self.last_speech_time = now
            self.buffer.append(chunk)
            return None

        if self.last_speech_time and (now - self.last_speech_time) > self.hangover_ms:
            utterance = np.concatenate(self.buffer)
            self.buffer = []
            self.last_speech_time = None
            return utterance

        return None
