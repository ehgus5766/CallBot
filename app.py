# app.py
from asr.whisper_asr import KoreanASR
from asr.m4t_s2tt import SideTranslator
from llm.openai_llm import LLMEngine
from tts.tts_engine import TTSEngine
from pipeline.main_pipeline import MainPipeline
from pipeline.side_pipeline import SidePipeline

asr = KoreanASR()
translator = SideTranslator()
llm = LLMEngine()
tts = TTSEngine()

main_pipe = MainPipeline(asr, llm, tts)
side_pipe = SidePipeline(translator)

