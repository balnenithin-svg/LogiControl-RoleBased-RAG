from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from app import main


class FakeProfileQuery:
    def select(self, _columns):
        return self

    def eq(self, _column, _value):
        return self

    def maybe_single(self):
        return self

    def execute(self):
        return SimpleNamespace(data={"role": "admin", "status": "Active"})


class FakeSupabase:
    auth = SimpleNamespace(
        get_user=lambda _token: SimpleNamespace(
            user=SimpleNamespace(
                app_metadata={},
                banned_until=None,
                id="test-user-id",
                email="test@example.com",
            )
        )
    )

    def table(self, _table_name):
        return FakeProfileQuery()


class FailingRAG:
    def __init__(self, error):
        self.error = error

    def ask(self, **_kwargs):
        raise self.error


def call_supabase_chat(monkeypatch, rag_error):
    monkeypatch.setattr(main, "supabase", FakeSupabase())
    monkeypatch.setattr(main, "rag", FailingRAG(rag_error))

    return main.chat_with_supabase_auth(
        main.ChatRequest(question="How should a delivery delay be handled?"),
        HTTPAuthorizationCredentials(scheme="Bearer", credentials="test-token"),
    )


def test_wrapped_gemini_resource_exhausted_maps_to_http_503(monkeypatch):
    cause = RuntimeError("429 RESOURCE_EXHAUSTED: daily quota exceeded")
    wrapped_error = RuntimeError("Unable to verify whether the question is in domain")
    wrapped_error.__cause__ = cause

    with pytest.raises(HTTPException) as error:
        call_supabase_chat(monkeypatch, wrapped_error)

    assert error.value.status_code == 503
    assert error.value.detail == (
        "AI service is temporarily unavailable. Please try again shortly."
    )


def test_unrelated_supabase_rag_exception_maps_to_http_500(monkeypatch):
    with pytest.raises(HTTPException) as error:
        call_supabase_chat(monkeypatch, RuntimeError("unexpected processing failure"))

    assert error.value.status_code == 500
    assert error.value.detail == "Unable to process the Supabase RAG query"


def test_supabase_rag_validation_error_remains_http_400(monkeypatch):
    with pytest.raises(HTTPException) as error:
        call_supabase_chat(monkeypatch, ValueError("Question cannot be empty"))

    assert error.value.status_code == 400
    assert error.value.detail == "Question cannot be empty"
