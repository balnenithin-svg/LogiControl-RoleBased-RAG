from types import SimpleNamespace

import pytest

import app.rag as rag_module
from app.rag import RoleBasedRAG


@pytest.fixture
def capture_model_configuration(monkeypatch):
    configurations = []

    def fake_embeddings(**kwargs):
        return SimpleNamespace()

    def fake_chat_model(**kwargs):
        configurations.append(kwargs)
        return SimpleNamespace()

    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")
    monkeypatch.setattr(
        rag_module,
        "GoogleGenerativeAIEmbeddings",
        fake_embeddings,
    )
    monkeypatch.setattr(
        rag_module,
        "ChatGoogleGenerativeAI",
        fake_chat_model,
    )
    monkeypatch.setattr(
        rag_module,
        "SupabaseRAG",
        lambda: SimpleNamespace(),
    )

    return configurations


def test_chat_model_defaults_to_gemini_flash_lite(
    monkeypatch,
    capture_model_configuration,
):
    monkeypatch.delenv("GEMINI_CHAT_MODEL", raising=False)

    RoleBasedRAG()

    configuration = capture_model_configuration[0]
    assert configuration["model"] == "gemini-3.5-flash-lite"
    assert "temperature" not in configuration


def test_chat_model_uses_gemini_chat_model_environment_variable(
    monkeypatch,
    capture_model_configuration,
):
    monkeypatch.setenv("GEMINI_CHAT_MODEL", "custom-gemini-model")

    RoleBasedRAG()

    configuration = capture_model_configuration[0]
    assert configuration["model"] == "custom-gemini-model"
    assert "temperature" not in configuration
