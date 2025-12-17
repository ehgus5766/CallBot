# runner/audio_player.py
import sounddevice as sd
import threading

class AudioPlayer:
    def __init__(self, samplerate=24000):
        self.samplerate = samplerate
        self._stop_event = threading.Event()

    def play(self, pcm_bytes_iter):
        self._stop_event.clear()

        for pcm in pcm_bytes_iter:
            if self._stop_event.is_set():
                break
            sd.play(pcm, samplerate=self.samplerate, blocking=False)

    def stop(self):
        self._stop_event.set()
        sd.stop()
