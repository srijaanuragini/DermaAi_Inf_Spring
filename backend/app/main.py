from contextlib import asynccontextmanager
from datetime import datetime, timezone
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import settings
from app.models.database import init_db, SessionLocal
from app.services.auth_service import seed_default_users
from app.routers import health_router, cases_router, images_router, auth_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Initialize DB tables, roles, and seed test accounts
    init_db()
    db = SessionLocal()
    try:
        seed_default_users(db)
    finally:
        db.close()

    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    settings.PREPROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    settings.HEATMAP_DIR.mkdir(parents=True, exist_ok=True)
    settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    yield
    # Teardown logic if needed

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="""
    ## DermAI Clinical Decision Support System (CDSS) API
    
    Clinical API specifications:
    - **Authentication & RBAC**: JWT Bearer token authentication with role-based access (`ADMIN`, `CLINICIAN`, `PATHOLOGIST`, `AUDITOR`).
    - **Case Ingest & Management**: Create cases from lesion image uploads, query case records, and enforce strict clinician ownership.
    - **Medical Image Ingest & Validation**: Deep raster integrity validation, magic-byte inspection, duplicate detection via MD5, and blur sharpness scoring.
    - **Health and Readiness Monitoring**: `/health` and `/ready` probes.
    
    ### Default Provisioned Accounts:
    | Username | Password | Role | Description |
    | :--- | :--- | :--- | :--- |
    | `dr_smith` | `ClinicianPass123!` | CLINICIAN | Primary examining dermatologist |
    | `dr_jones` | `ClinicianPass123!` | CLINICIAN | Second dermatologist (for cross-access testing) |
    | `admin` | `AdminPassword123!` | ADMIN | System administrator with full access |
    | `dr_patel` | `PathologistPass123!` | PATHOLOGIST | Pathologist entering biopsy reviews |
    | `auditor_doe` | `AuditorPass123!` | AUDITOR | Regulatory compliance auditor |
    """,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# Enable CORS for frontend clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------------------------------------
# Global Exception Handlers for Controlled Error Responses
# -------------------------------------------------------------

@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        headers=getattr(exc, "headers", None),
        content={
            "error_code": f"HTTP_{exc.status_code}",
            "detail": exc.detail,
            "path": request.url.path,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = []
    for error in exc.errors():
        field = " -> ".join([str(loc) for loc in error.get("loc", [])])
        errors.append(f"{field}: {error.get('msg')}")

    return JSONResponse(
        status_code=422,
        content={
            "error_code": "VALIDATION_ERROR",
            "detail": "; ".join(errors),
            "errors": exc.errors(),
            "path": request.url.path,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    )

@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error_code": "INTERNAL_SERVER_ERROR",
            "detail": "An unexpected server error occurred. System audit has logged this event.",
            "exception_type": type(exc).__name__,
            "path": request.url.path,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    )

# -------------------------------------------------------------
# Root & Router Mounts
# -------------------------------------------------------------

@app.get("/", tags=["Root"])
def root_index():
    return {
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "status": "operational",
        "documentation": "/docs",
        "openapi_schema": "/openapi.json",
        "auth_login": f"{settings.API_V1_PREFIX}/auth/login",
        "health_endpoint": "/health",
        "ready_endpoint": "/ready"
    }

# Health routes at root
app.include_router(health_router)

# Versioned API routes
app.include_router(auth_router, prefix=settings.API_V1_PREFIX)
app.include_router(cases_router, prefix=settings.API_V1_PREFIX)
app.include_router(images_router, prefix=settings.API_V1_PREFIX)
