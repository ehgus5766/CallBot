# audio/vad.py
import torch

class VAD:
    def __init__(self):
        self.model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False
        )

    def is_speech(self, audio_16k: torch.Tensor) -> float:
        with torch.no_grad():
            prob = self.model(audio_16k, 16000).item()
        return prob
