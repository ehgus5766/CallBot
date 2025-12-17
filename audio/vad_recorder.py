import sounddevice as sd
import numpy as np
import time

class VADRecorder:
    def __init__(
        self,
        device=1,
        sample_rate=16000,
        frame_size=480,
        start_energy=0.04,
        end_energy=0.03,
        min_speech_frames=6,        # 180ms
        max_silence_frames=20,      # ~600ms
        max_record_seconds=6.0,
        gain=5.0,
    ):
        self.device = device
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        self.start_energy = start_energy
        self.end_energy = end_energy
        self.min_speech_frames = min_speech_frames
        self.max_silence_frames = max_silence_frames
        self.max_record_seconds = max_record_seconds
        self.gain = gain

    def record_until_silence(self):
        frames = []
        speech_frames = 0
        silence_frames = 0
        speaking = False
        start_time = None
        stop_flag = False

        def callback(indata, frames_count, time_info, status):
            nonlocal speech_frames, silence_frames, speaking, start_time, stop_flag

            indata = np.clip(indata * self.gain, -1.0, 1.0)
            energy = np.abs(indata).mean()
            now = time.time()

            if stop_flag:
                return

            if not speaking:
                if energy >= self.start_energy:
                    speaking = True
                    start_time = now
                    speech_frames = 1
                    frames.append(indata.copy())
            else:
                frames.append(indata.copy())

                if energy >= self.end_energy:
                    speech_frames += 1
                    silence_frames = 0
                else:
                    silence_frames += 1

                if silence_frames >= self.max_silence_frames:
                    print(f"[VAD 종료] silence_frames={silence_frames}, duration={now - start_time:.2f}s")
                    stop_flag = True

                if now - start_time > self.max_record_seconds:
                    print(f"[VAD 종료: TIMEOUT] duration={now - start_time:.2f}s")
                    stop_flag = True

        with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                blocksize=self.frame_size,
                device=self.device,
                dtype="float32",
                callback=callback,
        ):
            print("[말하세요]")
            while not stop_flag:
                sd.sleep(50)

        if speech_frames < self.min_speech_frames:
            print("[발화 너무 짧음 - 무시]")
            return None

        return np.concatenate(frames).squeeze()

