# pipeline/main_pipeline.py
class MainPipeline:
    def __init__(self, asr, llm, tts):
        self.asr = asr
        self.llm = llm
        self.tts = tts

    async def handle_utterance(self, audio_np, session):
        # 1. ASR
        user_text = self.asr.transcribe(audio_np)
        print(f"[USER] {user_text}")
        session.add_user(user_text)

        # 2. LLM → TTS streaming
        async for token in self.llm.stream_response(session.messages()):
            session.add_bot(token)

            async for audio_chunk in self.tts.stream(token):
                yield audio_chunk
