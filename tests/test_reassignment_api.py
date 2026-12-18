from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_reassignment_routes_are_registered_as_post_endpoints():
    routes = {
        (route.path, method)
        for route in app.routes
        for method in getattr(route, "methods", set())
    }

    assert ("/agent/reassign/start", "POST") in routes
    assert ("/agent/reassign/{thread_id}/decision", "POST") in routes


def test_reassignment_start_preflight_allows_local_frontend_credentials():
    response = client.options(
        "/agent/reassign/start",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert response.headers["access-control-allow-credentials"] == "true"
    assert "POST" in response.headers["access-control-allow-methods"]
    allowed_headers = response.headers["access-control-allow-headers"].lower()
    assert "authorization" in allowed_headers
    assert "content-type" in allowed_headers


def test_reassignment_decision_preflight_is_handled():
    response = client.options(
        "/agent/reassign/test-thread/decision",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"
