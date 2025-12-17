import numpy as np
import sounddevice as sd
from asr.m4t_asr_min import M4TASR


def record(seconds=3, sr=16000):
    audio = sd.rec(
        int(seconds * sr),
        samplerate=sr,
        channels=1,
        dtype="float32"
    )
    sd.wait()
    return audio.squeeze(-1)


if __name__ == "__main__":
    asr = M4TASR(src_lang="kor")

    print("Recording...")
    audio = record(seconds=3)
    print("Done. Transcribing...")

    text = asr.transcribe(audio, sampling_rate=16000)
    print("ASR:", text)
