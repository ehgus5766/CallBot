import subprocess
import tempfile
import soundfile as sf
import os

class EdgeTTSSync:
    def __init__(self, voice="en-US-JennyNeural"):
        self.voice = voice

    def synthesize(self, text: str):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            wav_path = f.name

        cmd = [
            "edge-tts",
            "--voice", self.voice,
            "--text", text,
            "--write-media", wav_path,
        ]

        #  여기서 완전히 blocking
        subprocess.run(cmd, check=True)

        audio, sr = sf.read(wav_path, dtype="float32")
        os.remove(wav_path)

        return audio, sr
