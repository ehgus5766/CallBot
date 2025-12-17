import torch
import numpy as np
from transformers import AutoTokenizer, SeamlessM4TForSpeechToText


class M4TASR:
    def __init__(
        self,
        model_name: str = "facebook/seamless-m4t-medium",
        device: str | None = None,
        dtype: torch.dtype | None = None,
        src_lang: str = "kor"
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or (torch.float16 if self.device == "cuda" else torch.float32)

        # 토크나이저만 사용 (feature extractor 로딩 회피)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.model = SeamlessM4TForSpeechToText.from_pretrained(
            model_name,
            torch_dtype=self.dtype
        ).to(self.device).eval()

        self.src_lang = src_lang

    @torch.inference_mode()
    def transcribe(self, audio: np.ndarray, sampling_rate: int = 16000) -> str:
        """
        audio: float32 numpy array, shape (T,)
        sampling_rate: must be 16000
        """
        if sampling_rate != 16000:
            raise ValueError("sampling_rate must be 16000")

        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # tokenizer가 audio 입력을 직접 처리
        inputs = self.tokenizer(
            audio=audio,
            sampling_rate=sampling_rate,
            return_tensors="pt"
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        generated = self.model.generate(
            **inputs,
            tgt_lang="eng",      # 출력 언어 (원하면 kor 등으로 변경)
            src_lang=self.src_lang,
            max_new_tokens=256
        )

        text = self.tokenizer.batch_decode(
            generated, skip_special_tokens=True
        )[0]

        return text
