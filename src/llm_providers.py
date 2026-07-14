"""Pluggable LLM layer. Every provider exposes the same tiny interface:

    provider.generate(system: str, messages: list[{"role","content"}], model: str) -> str

so query_engine.py never has to know which vendor is actually answering.
Provider SDKs are imported lazily inside each class so choosing, say,
Ollama doesn't require the OpenAI or Gemini packages to be installed.

Select a provider via the LLM_PROVIDER env var (see config.py / .env.example):
    LLM_PROVIDER=anthropic   (default)
    LLM_PROVIDER=openai
    LLM_PROVIDER=gemini
    LLM_PROVIDER=ollama
"""

from . import config


class LLMProvider:
    name = "base"

    def generate(self, system: str, messages: list, model: str) -> str:
        raise NotImplementedError


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self):
        from anthropic import Anthropic
        self._client = Anthropic()  # reads ANTHROPIC_API_KEY

    def generate(self, system, messages, model):
        resp = self._client.messages.create(
            model=model, max_tokens=1000, system=system, messages=messages,
        )
        return "".join(b.text for b in resp.content if b.type == "text")


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self):
        from openai import OpenAI
        self._client = OpenAI()  # reads OPENAI_API_KEY

    def generate(self, system, messages, model):
        chat_messages = [{"role": "system", "content": system}] + messages
        resp = self._client.chat.completions.create(
            model=model, max_tokens=1000, messages=chat_messages,
        )
        return resp.choices[0].message.content or ""


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self):
        from google import genai
        self._client = genai.Client()  # reads GEMINI_API_KEY / GOOGLE_API_KEY

    def generate(self, system, messages, model):
        # Gemini has no separate "assistant" history concept here; fold the
        # conversation into a single turn-formatted prompt for simplicity.
        convo = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        resp = self._client.models.generate_content(
            model=model,
            contents=convo,
            config={"system_instruction": system, "max_output_tokens": 1000},
        )
        return resp.text or ""


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self):
        import requests
        self._requests = requests
        self._base_url = config.OLLAMA_BASE_URL

    def generate(self, system, messages, model):
        chat_messages = [{"role": "system", "content": system}] + messages
        resp = self._requests.post(
            f"{self._base_url}/api/chat",
            json={"model": model, "messages": chat_messages, "stream": False},
            timeout=200,
        )
        resp.raise_for_status()
        return resp.json().get("message", {}).get("content", "")


_PROVIDERS = {
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
    "gemini": GeminiProvider,
    "ollama": OllamaProvider,
}

_MODEL_DEFAULTS = {
    "anthropic": config.ANTHROPIC_MODEL,
    "openai": config.OPENAI_MODEL,
    "gemini": config.GEMINI_MODEL,
    "ollama": config.OLLAMA_MODEL,
}


def get_llm_provider(provider_name: str = None):
    """Instantiate the configured provider. Raises a clear error if the
    chosen provider's SDK isn't installed rather than failing deep inside a
    request."""
    name = (provider_name or config.LLM_PROVIDER).lower()
    if name not in _PROVIDERS:
        raise ValueError(
            f"Unknown LLM_PROVIDER '{name}'. Choose one of: {', '.join(_PROVIDERS)}"
        )
    try:
        return _PROVIDERS[name](), _MODEL_DEFAULTS[name]
    except ImportError as e:
        raise ImportError(
            f"LLM_PROVIDER='{name}' requires an extra dependency that isn't installed. "
            f"See requirements-llm-extra.txt. Original error: {e}"
        )
