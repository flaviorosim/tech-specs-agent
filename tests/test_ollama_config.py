"""Check startup configuration without changing the clients already imported by pytest."""

import runpy

import pytest

from tech_specs import ollama_config


@pytest.mark.parametrize(("setting", "base", "host"), [
    (None, "http://127.0.0.1:11434", "127.0.0.1:11434"),
    ("  ", "http://127.0.0.1:11434", "127.0.0.1:11434"),
    ("http://ollama:11434", "http://ollama:11434", "ollama:11434"),
    (" http://ollama:11434/ ", "http://ollama:11434", "ollama:11434"),
    ("https://example.test:9443/llm/", "https://example.test:9443/llm", "example.test:9443"),
])
def test_ollama_endpoints(monkeypatch, setting, base, host):
    if setting is None:
        monkeypatch.delenv("TECH_SPECS_OLLAMA_URL", raising=False)
    else:
        monkeypatch.setenv("TECH_SPECS_OLLAMA_URL", setting)

    config = runpy.run_path(ollama_config.__file__)
    assert config["OLLAMA_BASE_URL"] == base
    assert config["OLLAMA_HOST"] == host
    assert config["OLLAMA_CHAT_URL"] == f"{base}/api/chat"
    assert config["OLLAMA_TAGS_URL"] == f"{base}/api/tags"


@pytest.mark.parametrize("setting", [
    "ollama:11434",
    "http://user@ollama:11434",
    "http://ollama:11434?query=value",
    "http://ollama:11434#fragment",
])
def test_invalid_ollama_base_url(monkeypatch, setting):
    monkeypatch.setenv("TECH_SPECS_OLLAMA_URL", setting)
    with pytest.raises(ValueError, match="TECH_SPECS_OLLAMA_URL"):
        runpy.run_path(ollama_config.__file__)
