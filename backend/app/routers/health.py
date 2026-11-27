import time
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, status, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import text
from app.models.database import get_db
from app.schemas.api_schemas import HealthResponse, ReadinessResponse
from app.config import settings

router = APIRouter(tags=["Health & Diagnostics"])

START_TIME = time.time()

@router.get("/health", response_model=HealthResponse, summary="Service Health Probe")
def health_check(db: Session = Depends(get_db)):
    """
    Liveness probe: verifies that the FastAPI application is alive and can query the database.
    """
    try:
        db.execute(text("SELECT 1"))
        db_status = "connected"
    except Exception as e:
        db_status = f"unhealthy: {str(e)}"

    uptime = time.time() - START_TIME
    return HealthResponse(
        status="healthy" if db_status == "connected" else "degraded",
        version=settings.VERSION,
        uptime_seconds=round(uptime, 2),
        database=db_status,
        timestamp=datetime.now(timezone.utc)
    )

@router.get("/ready", response_model=ReadinessResponse, summary="Operational Readiness Probe")
def readiness_check(db: Session = Depends(get_db)):
    """
    Readiness probe: validates database connectivity and storage directory writeability.
    """
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    storage_ok = False
    test_file = settings.UPLOAD_DIR / ".ready_probe"
    try:
        settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        test_file.write_text("probe_ok")
        if test_file.exists():
            test_file.unlink()
            storage_ok = True
    except Exception:
        storage_ok = False

    is_ready = db_ok and storage_ok
    if not is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service dependencies not fully initialized."
        )

    return ReadinessResponse(
        ready=True,
        database_accessible=db_ok,
        storage_writable=storage_ok,
        details={
            "database_driver": "sqlite" if settings.DATABASE_URL.startswith("sqlite") else "postgresql",
            "storage_upload_dir": str(settings.UPLOAD_DIR)
        },
        timestamp=datetime.now(timezone.utc)
    )

