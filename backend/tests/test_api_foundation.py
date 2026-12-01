"""Tests for the Phase 6.2 FastAPI foundation."""

from fastapi.testclient import TestClient

from backend.app.main import app


client = TestClient(app, raise_server_exceptions=False)


def test_application_initialization():
    assert app.title == "HireVerify AI"


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["message"] == "HireVerify AI API is running."
    assert data["data"]["application"] == "HireVerify AI"
    assert data["data"]["docs"] == "/docs"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["application"] == "HireVerify AI"
    assert data["database"] == "healthy"
    assert "timestamp" in data


def test_versioned_health_endpoint():
    response = client.get("/api/v1/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["database"] == "healthy"


def test_swagger_documentation():
    response = client.get("/docs")

    assert response.status_code == 200


def test_openapi_schema():
    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    assert schema["info"]["title"] == "HireVerify AI"

    assert "/health" in schema["paths"]

    assert "/api/v1/health" in schema["paths"]


def test_cors_middleware_is_configured():
    middleware_names = [
        middleware.cls.__name__
        for middleware in app.user_middleware
    ]

    assert "CORSMiddleware" in middleware_names


def test_cors_allowed_origin():
    response = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
        },
    )

    assert response.status_code == 200

    assert (
        response.headers.get("access-control-allow-origin")
        == "http://localhost:3000"
    )


def test_http_exception_handler():
    from fastapi import HTTPException

    test_app = app

    @test_app.get("/test-http-error")
    def test_http_error():
        raise HTTPException(
            status_code=404,
            detail="Test resource not found.",
        )

    response = client.get("/test-http-error")

    assert response.status_code == 404

    data = response.json()

    assert data["success"] is False
    assert data["error"] == "HTTP_ERROR"
    assert data["message"] == "Test resource not found."


def test_unexpected_exception_handler():
    test_app = app

    @test_app.get("/test-internal-error")
    def test_internal_error():
        raise RuntimeError("Internal test exception")

    response = client.get(
        "/test-internal-error",
        headers={"Accept": "application/json"},
    )

    assert response.status_code == 500

    data = response.json()

    assert data["success"] is False

    assert data["error"] == "INTERNAL_SERVER_ERROR"

    assert (
        data["message"]
        == "An unexpected internal server error occurred."
    )

    assert "Internal test exception" not in response.text