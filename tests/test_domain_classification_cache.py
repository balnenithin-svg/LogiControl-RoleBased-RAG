from types import SimpleNamespace

import pytest

import app.rag as rag_module
from app.rag import (
    DOMAIN_CLASSIFICATION_CACHE_MAX_ENTRIES,
    DOMAIN_CLASSIFICATION_CACHE_TTL_SECONDS,
    RoleBasedRAG,
    _domain_classification_cache,
    _domain_classification_cache_lock,
)


@pytest.fixture(autouse=True)
def clear_domain_classification_cache():
    with _domain_classification_cache_lock:
        _domain_classification_cache.clear()
    yield
    with _domain_classification_cache_lock:
        _domain_classification_cache.clear()


def make_classifier(responses):
    rag = RoleBasedRAG.__new__(RoleBasedRAG)
    calls = []

    def generate_answer_with_retry(prompt):
        calls.append(prompt)
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    rag.generate_answer_with_retry = generate_answer_with_retry
    return rag, calls


def test_classification_cache_hit_uses_trimmed_collapsed_casefolded_question():
    rag, calls = make_classifier(["YES"])

    assert rag.is_logistics_question("  Where\n IS\tMy Shipment?  ") is True
    assert rag.is_logistics_question("where is my shipment?") is True

    assert len(calls) == 1


def test_classification_cache_expires_after_ttl(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(
        rag_module,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0]),
    )
    rag, calls = make_classifier(["YES", "NO"])

    assert rag.is_logistics_question("shipment status") is True
    clock[0] += DOMAIN_CLASSIFICATION_CACHE_TTL_SECONDS
    assert rag.is_logistics_question("shipment status") is False

    assert len(calls) == 2


def test_classification_cache_evicts_oldest_entry_at_size_limit():
    rag, calls = make_classifier(
        ["YES"] * (DOMAIN_CLASSIFICATION_CACHE_MAX_ENTRIES + 2)
    )

    for index in range(DOMAIN_CLASSIFICATION_CACHE_MAX_ENTRIES + 1):
        assert rag.is_logistics_question(f"question {index}") is True

    assert (
        len(_domain_classification_cache)
        == DOMAIN_CLASSIFICATION_CACHE_MAX_ENTRIES
    )

    # The first inserted question was evicted, so it requires classification again.
    assert rag.is_logistics_question("question 0") is True
    assert len(calls) == DOMAIN_CLASSIFICATION_CACHE_MAX_ENTRIES + 2


def test_failed_classification_is_not_cached():
    rag, calls = make_classifier([RuntimeError("classifier unavailable"), "YES"])

    with pytest.raises(RuntimeError, match="Unable to verify"):
        rag.is_logistics_question("shipment status")

    assert len(_domain_classification_cache) == 0
    assert rag.is_logistics_question("shipment status") is True
    assert len(calls) == 2
