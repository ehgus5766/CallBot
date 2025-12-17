# asr/whisper_asr.py
from faster_whisper import WhisperModel

class KoreanASR:
    def __init__(self):
        self.model = WhisperModel(
            "medium",
            device="cuda",
            compute_type="float16"
        )

    def transcribe(self, audio_np):
        segments, _ = self.model.transcribe(
            audio_np,
            language="ko",
            vad_filter=False
        )
        return "".join(seg.text for seg in segments)
