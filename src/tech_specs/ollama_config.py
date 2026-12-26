"""Ollama endpoints shared by the UI and model clients, read at startup."""

import os
from urllib.parse import urlsplit


def _base_url() -> str:
    value = os.getenv("TECH_SPECS_OLLAMA_URL", "").strip() or "http://127.0.0.1:11434"
    url = urlsplit(value)
    if (url.scheme not in {"http", "https"} or not url.hostname
            or url.username is not None or url.query or url.fragment):
        raise ValueError("TECH_SPECS_OLLAMA_URL must be an HTTP(S) base URL without credentials, query or fragment")
    return value.rstrip("/")


OLLAMA_BASE_URL = _base_url()
OLLAMA_HOST = urlsplit(OLLAMA_BASE_URL).netloc
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE_URL}/api/tags"
