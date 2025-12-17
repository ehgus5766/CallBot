# asr/m4t_s2tt.py
import torch
from seamless_communication.models.inference import Translator

class SideTranslator:
    def __init__(self):
        self.translator = Translator(
            model_name_or_path="facebook/seamless-m4t-v2-large",
            device=torch.device("cuda"),
            dtype=torch.float16
        )

    def translate(self, audio_np):
        result = self.translator.predict(
            audio=audio_np,
            task_str="s2tt",
            src_lang="kor",
            tgt_lang="eng"
        )
        return result.text
