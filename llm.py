"""Google Gemini chat wrapper with streaming. When no API key is configured, `available` is False
and agents fall back to their deterministic, data-grounded report writer."""
import logging

import config

log = logging.getLogger(__name__)


class GeminiLLM:
    def __init__(self, api_key=None, model=None):
        self.api_key = api_key or config.GEMINI_API_KEY
        self.model = model or config.GEMINI_MODEL
        self.client = None
        self.error = None
        if not self.api_key:
            self.error = 'GEMINI_API_KEY is not set'
            return
        try:
            from google import genai
            self.client = genai.Client(api_key=self.api_key)
        except Exception as e:  # pragma: no cover
            self.error = f'Gemini client could not be created: {e}'

    @property
    def available(self):
        return self.client is not None

    def status(self):
        return {'provider': 'Google Gemini', 'model': self.model, 'available': self.available, 'error': self.error}

    @staticmethod
    def _contents(history, user_message):
        from google.genai import types
        contents = []
        for msg in history:
            role = 'model' if msg['role'] == 'assistant' else 'user'
            if msg.get('content'):
                contents.append(types.Content(role=role, parts=[types.Part(text=msg['content'])]))
        contents.append(types.Content(role='user', parts=[types.Part(text=user_message)]))
        return contents

    def stream(self, system_prompt, history, user_message, temperature=0.3):
        """Yield text chunks of the model's answer."""
        from google.genai import types
        cfg = types.GenerateContentConfig(system_instruction=system_prompt, temperature=temperature)
        for chunk in self.client.models.generate_content_stream(
                model=self.model, contents=self._contents(history, user_message), config=cfg):
            if chunk.text:
                yield chunk.text

    def complete(self, system_prompt, user_message, temperature=0.0):
        from google.genai import types
        cfg = types.GenerateContentConfig(system_instruction=system_prompt, temperature=temperature)
        resp = self.client.models.generate_content(model=self.model, contents=user_message, config=cfg)
        return resp.text or ''
