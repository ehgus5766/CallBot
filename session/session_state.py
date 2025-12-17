# session/session_state.py
class SessionState:
    def __init__(self):
        self.history = []

    def add_user(self, text):
        self.history.append({"role": "user", "content": text})

    def add_bot(self, text):
        self.history.append({"role": "assistant", "content": text})

    def messages(self):
        return self.history
