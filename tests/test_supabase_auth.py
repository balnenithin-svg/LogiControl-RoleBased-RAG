from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.testclient import TestClient

from app.agent.auth import authenticate_supabase_user
from app import main


client = TestClient(main.app)


class FakeProfileQuery:
    def __init__(self, data=None, error=None):
        self.data = data
        self.error = error

    def select(self, _columns):
        return self

    def eq(self, _column, _value):
        return self

    def maybe_single(self):
        return self

    def execute(self):
        if self.error:
            raise self.error
        return SimpleNamespace(data=self.data)


class FakeSupabase:
    def __init__(self, user=None, profile=None, profile_error=None, auth_error=None):
        self.auth = SimpleNamespace(get_user=self.get_user)
        self.user = user
        self.profile = profile
        self.profile_error = profile_error
        self.auth_error = auth_error

    def get_user(self, _access_token):
        if self.auth_error:
            raise self.auth_error
        return SimpleNamespace(user=self.user)

    def table(self, _table_name):
        return FakeProfileQuery(self.profile, self.profile_error)


class FakeRAG:
    def ask(self, question, role):
        return {
            "answer": f"answer for {role}",
            "sources": ["policy.txt"],
            "source_details": [{"source": "policy.txt"}],
        }


def make_user(**overrides):
    values = {
        "app_metadata": {},
        "banned_until": None,
        "id": "user-id",
        "email": "user@example.com",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    "role",
    ["admin", "operations", "dispatcher", "customer_support"],
)
def test_authentication_accepts_all_chat_roles(role):
    supabase = FakeSupabase(
        user=make_user(app_metadata={"role": "ignored"}),
        profile={"role": role, "status": "Active"},
    )

    user = authenticate_supabase_user(
        supabase,
        "access-token",
        {"admin", "operations", "dispatcher", "customer_support"},
    )

    assert user == {
        "user_id": "user-id",
        "username": "user@example.com",
        "role": role,
    }


def test_authentication_rejects_invalid_access_token():
    supabase = FakeSupabase(auth_error=RuntimeError("invalid token"))

    with pytest.raises(HTTPException) as error:
        authenticate_supabase_user(supabase, "invalid-token", {"admin"})

    assert error.value.status_code == 401
    assert error.value.detail == "Invalid or expired Supabase session"


@pytest.mark.parametrize(
    ("user", "status_code", "detail"),
    [
        (
            make_user(app_metadata={"status": "inactive"}),
            403,
            "This account has been deactivated",
        ),
        (
            make_user(banned_until="2999-01-01T00:00:00Z"),
            403,
            "This account is currently suspended",
        ),
    ],
)
def test_authentication_rejects_inactive_or_suspended_users(
    user, status_code, detail
):
    supabase = FakeSupabase(
        user=user,
        profile={"role": "admin", "status": "Active"},
    )

    with pytest.raises(HTTPException) as error:
        authenticate_supabase_user(supabase, "access-token", {"admin"})

    assert error.value.status_code == status_code
    assert error.value.detail == detail


@pytest.mark.parametrize(
    ("profile", "expected_detail"),
    [
        (None, "User profile not found"),
        (
            {"role": "unknown", "status": "Active"},
            "Invalid or unauthorized user role",
        ),
    ],
)
def test_authentication_rejects_missing_or_unauthorized_profile(
    profile, expected_detail
):
    supabase = FakeSupabase(user=make_user(), profile=profile)

    with pytest.raises(HTTPException) as error:
        authenticate_supabase_user(supabase, "access-token", {"admin"})

    assert error.value.status_code == 403
    assert error.value.detail == expected_detail


def test_authentication_rejects_inactive_profile_status():
    supabase = FakeSupabase(
        user=make_user(),
        profile={"role": "admin", "status": "Inactive"},
    )

    with pytest.raises(HTTPException) as error:
        authenticate_supabase_user(supabase, "access-token", {"admin"})

    assert error.value.status_code == 403
    assert error.value.detail == "This account has been deactivated"


def test_authentication_allows_null_profile_status_for_existing_profiles():
    supabase = FakeSupabase(
        user=make_user(),
        profile={"role": "admin", "status": None},
    )

    user = authenticate_supabase_user(supabase, "access-token", {"admin"})

    assert user["role"] == "admin"


def test_authentication_rejects_unrecognized_profile_status():
    supabase = FakeSupabase(
        user=make_user(),
        profile={"role": "admin", "status": "Pending"},
    )

    with pytest.raises(HTTPException) as error:
        authenticate_supabase_user(supabase, "access-token", {"admin"})

    assert error.value.status_code == 403
    assert error.value.detail == "Invalid or unauthorized user profile status"


def test_authentication_maps_profile_lookup_failure_to_service_unavailable():
    supabase = FakeSupabase(
        user=make_user(),
        profile_error=RuntimeError("profile service unavailable"),
    )

    with pytest.raises(HTTPException) as error:
        authenticate_supabase_user(supabase, "access-token", {"admin"})

    assert error.value.status_code == 503
    assert error.value.detail == "Unable to verify user profile"


@pytest.mark.parametrize(
    "path",
    ["/chat", "/chat/supabase"],
)
@pytest.mark.parametrize(
    "role",
    ["admin", "operations", "dispatcher", "customer_support"],
)
def test_chat_routes_use_supabase_auth_and_preserve_role_responses(
    monkeypatch, path, role
):
    monkeypatch.setattr(
        main,
        "supabase",
        FakeSupabase(
            user=make_user(),
            profile={"role": role, "status": "Active"},
        ),
    )
    monkeypatch.setattr(main, "rag", FakeRAG())

    response = client.post(
        path,
        headers={"Authorization": "Bearer access-token"},
        json={"question": "What is the relevant policy?"},
    )

    assert response.status_code == 200
    assert response.json()["role"] == role
    assert response.json()["answer"] == f"answer for {role}"
    assert response.json()["sources"] == ["policy.txt"]
    assert response.json()["source_details"] == [{"source": "policy.txt"}]


def test_chat_rejects_invalid_supabase_token(monkeypatch):
    monkeypatch.setattr(
        main,
        "supabase",
        FakeSupabase(auth_error=RuntimeError("invalid token")),
    )

    response = client.post(
        "/chat",
        headers={"Authorization": "Bearer invalid-token"},
        json={"question": "What is the relevant policy?"},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid or expired Supabase session"


def test_legacy_login_token_remains_usable_during_migration(monkeypatch):
    monkeypatch.setattr(
        main,
        "SECRET_KEY",
        "test-only-signing-key-for-jwt-compatibility-check",
    )
    monkeypatch.setattr(
        main,
        "USERS",
        {"admin": {"password": "test-only-password", "role": "admin"}},
    )
    monkeypatch.setattr(main, "rag", FakeRAG())

    login_response = client.post(
        "/login",
        json={"username": "admin", "password": "test-only-password"},
    )

    assert login_response.status_code == 200
    access_token = login_response.json()["access_token"]
    chat_response = client.post(
        "/chat",
        headers={"Authorization": f"Bearer {access_token}"},
        json={"question": "What is the relevant policy?"},
    )

    assert chat_response.status_code == 200
    assert chat_response.json()["role"] == "admin"
    assert chat_response.json()["answer"] == "answer for admin"


@pytest.mark.parametrize(
    ("role", "allowed"),
    [
        ("admin", True),
        ("operations", True),
        ("dispatcher", True),
        ("customer_support", False),
    ],
)
def test_reassignment_role_permissions_are_preserved(
    monkeypatch, role, allowed
):
    monkeypatch.setattr(
        main,
        "supabase",
        FakeSupabase(
            user=make_user(),
            profile={"role": role, "status": "Active"},
        ),
    )
    credentials = HTTPAuthorizationCredentials(
        scheme="Bearer",
        credentials="access-token",
    )

    if allowed:
        assert main.get_agent_user(credentials)["role"] == role
    else:
        with pytest.raises(HTTPException) as error:
            main.get_agent_user(credentials)
        assert error.value.status_code == 403


def test_reassignment_decision_requires_workflow_ownership(monkeypatch):
    thread_id = "other-users-workflow"
    monkeypatch.setitem(
        main.pending_agent_workflows,
        thread_id,
        {"user_id": "owner-user-id", "username": "owner", "role": "admin"},
    )

    with pytest.raises(HTTPException) as error:
        main.decide_agent_reassignment(
            thread_id,
            main.AgentDecisionRequest(approved=True),
            current_user={
                "user_id": "different-user-id",
                "username": "other",
                "role": "admin",
            },
        )

    assert error.value.status_code == 403
    assert error.value.detail == "You are not authorized to decide this workflow."


def test_legacy_login_route_remains_registered():
    routes = {
        (route.path, method)
        for route in main.app.routes
        for method in getattr(route, "methods", set())
    }

    assert ("/login", "POST") in routes
