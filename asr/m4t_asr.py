import torch
import numpy as np
from transformers import (
    SeamlessM4TProcessor,
    SeamlessM4TForSpeechToText,
)

class M4TASR:
    def __init__(self, model_name="facebook/seamless-m4t-v2-large"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.processor = SeamlessM4TProcessor.from_pretrained(model_name)
        self.model = SeamlessM4TForSpeechToText.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device)

        self.model.eval()

    def transcribe(self, audio_np: np.ndarray) -> str:
        inputs = self.processor(
            audio=audio_np,
            sampling_rate=16000,
            return_tensors="pt",
            src_lang="kor",
        )

        for k in inputs:
            inputs[k] = inputs[k].to(self.device, dtype=self.model.dtype)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                tgt_lang="kor",
                max_new_tokens=128,
                num_beams=1,
            )

        text = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )[0]

        return text.strip()

