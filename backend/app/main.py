
"""Main FastAPI application for HireVerify AI."""
from backend.app.api.workflow_routes import router as workflow_router
import logging
from backend.app.api.document_routes import router as document_router
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.routes import router as health_router
from backend.app.api.schemas import APIResponse, ErrorResponse
from backend.app.core.config import settings
from backend.app.api.candidate_job_routes import router as candidate_job_router


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger("hireverify.api")


app = FastAPI(
    title=settings.app_name,
    description=settings.app_description,
    version=settings.app_version,
    debug=settings.debug,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)


# ---------------------------------------------------------
# CORS
# ---------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------

@app.exception_handler(HTTPException)
async def http_exception_handler(
    request: Request,
    exc: HTTPException,
):
    """Handle FastAPI HTTP exceptions."""

    error_response = ErrorResponse(
        error="HTTP_ERROR",
        message=str(exc.detail),
        details=None,
    )

    return JSONResponse(
        status_code=exc.status_code,
        content=error_response.model_dump(mode="json"),
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
):
    """Handle request validation errors safely."""

    # Remove non-JSON-serializable objects such as ValueError
    # from Pydantic's error context.
    sanitized_errors = []

    for error in exc.errors():
        sanitized_errors.append(
            {
                "field": ".".join(
                    str(location_item)
                    for location_item in error.get("loc", [])
                ),
                "message": error.get("msg", "Validation error"),
                "type": error.get("type", "validation_error"),
            }
        )

    error_response = ErrorResponse(
        error="VALIDATION_ERROR",
        message="Request validation failed.",
        details=sanitized_errors,
    )

    return JSONResponse(
        status_code=422,
        content=error_response.model_dump(mode="json"),
    )


@app.exception_handler(Exception)
async def general_exception_handler(
    request: Request,
    exc: Exception,
):
    """Handle unexpected application exceptions."""

    logger.exception(
        "Unexpected application error on %s",
        request.url.path,
    )

    error_response = ErrorResponse(
        error="INTERNAL_SERVER_ERROR",
        message="An unexpected internal server error occurred.",
        details=None,
    )

    return JSONResponse(
        status_code=500,
        content=error_response.model_dump(mode="json"),
    )


# ---------------------------------------------------------
# Root endpoint
# ---------------------------------------------------------

@app.get(
    "/",
    response_model=APIResponse,
    tags=["General"],
)
def root():
    """Application root endpoint."""

    return APIResponse(
        success=True,
        message="HireVerify AI API is running.",
        data={
            "application": settings.app_name,
            "version": settings.app_version,
            "docs": "/docs",
            "health": "/health",
        },
    )


# ---------------------------------------------------------
# Routers
# ---------------------------------------------------------

app.include_router(health_router)
app.include_router(candidate_job_router)
app.include_router(document_router)
app.include_router(workflow_router)
# ---------------------------------------------------------
# Application lifecycle
# ---------------------------------------------------------

@app.on_event("startup")
async def startup_event():
    """Log application startup."""

    logger.info(
        "%s version %s starting.",
        settings.app_name,
        settings.app_version,
    )


@app.on_event("shutdown")
async def shutdown_event():
    """Log application shutdown."""

    logger.info("%s shutting down.", settings.app_name)
