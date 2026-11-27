import os
import io
import urllib.parse
from typing import Optional, Dict, Any
import pytest
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from fastapi import UploadFile, HTTPException

# Ensure backend and workspace are in path
import sys
workspace_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
backend_path = os.path.join(workspace_path, "backend")

if workspace_path not in sys.path:
    sys.path.insert(0, workspace_path)
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from app.models.database import Base, get_db, Role, User
from app.main import root_index
from app.routers.health import health_check, readiness_check
from app.routers.auth import login, get_me
from app.routers.cases import create_case, get_case, list_cases, upload_and_create_case
from app.routers.images import upload_case_image
from app.schemas.api_schemas import CaseCreate, LoginRequest
from app.services.auth_service import AuthService, seed_default_users

TEST_DATABASE_URL = "sqlite:///:memory:"

test_engine = create_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

@pytest.fixture(scope="session", autouse=True)
def setup_test_db():
    Base.metadata.create_all(bind=test_engine)
    db = TestingSessionLocal()
    roles = [
        Role(role_name="ADMIN", description="System admin"),
        Role(role_name="CLINICIAN", description="Clinician"),
        Role(role_name="PATHOLOGIST", description="Pathologist"),
        Role(role_name="AUDITOR", description="Auditor")
    ]
    db.add_all(roles)
    db.commit()
    seed_default_users(db)
    db.close()
    yield
    Base.metadata.drop_all(bind=test_engine)

@pytest.fixture
def db_session():
    connection = test_engine.connect()
    transaction = connection.begin()
    session = TestingSessionLocal(bind=connection)
    yield session
    session.close()
    if transaction.is_active:
        transaction.rollback()
    connection.close()

class DirectTestResponse:
    def __init__(self, status_code: int, data: Any):
        self.status_code = status_code
        self._data = data
        self.headers = dict(getattr(data, "headers", {}))
        if hasattr(data, "media_type") and data.media_type:
            self.headers["content-type"] = data.media_type

    @property
    def content(self) -> bytes:
        if hasattr(self._data, "path") and os.path.exists(self._data.path):
            with open(self._data.path, "rb") as f:
                return f.read()
        return b""

    def json(self):
        if hasattr(self._data, "model_dump"):
            return self._data.model_dump(mode="json")
        elif isinstance(self._data, dict):
            return self._data
        return self._data

class DirectFastAPITestClient:
    """
    Direct synchronous test client that invokes API routes directly with dependency injection.
    Supports JWT Bearer authentication, role checks, and ownership verification.
    """
    def __init__(self, db_session):
        self.db = db_session

    def _resolve_user(self, headers: Optional[Dict[str, str]] = None) -> Optional[User]:
        if not headers or "Authorization" not in headers:
            return None
        auth_val = headers["Authorization"]
        if not auth_val.startswith("Bearer "):
            return None
        token = auth_val.split("Bearer ", 1)[1]
        try:
            payload = AuthService.decode_access_token(token)
            user_id = payload.get("sub")
            if not user_id:
                return None
            return self.db.query(User).filter(User.user_id == user_id).first()
        except HTTPException:
            return None

    def get(self, path: str, headers: Optional[Dict[str, str]] = None):
        parsed = urllib.parse.urlparse(path)
        route_path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)
        current_user = self._resolve_user(headers)

        try:
            if route_path == "/":
                return DirectTestResponse(200, root_index())
            elif route_path == "/health":
                res = health_check(self.db)
                return DirectTestResponse(200, res)
            elif route_path == "/ready":
                res = readiness_check(self.db)
                return DirectTestResponse(200, res)
            elif route_path == "/api/v1/auth/me":
                if not current_user:
                    return DirectTestResponse(401, {"detail": "Authentication credentials were not provided."})
                res = get_me(current_user=current_user)
                return DirectTestResponse(200, res)
            elif "/images/" in route_path and route_path.endswith("/preprocess"):
                if not current_user:
                    return DirectTestResponse(401, {"detail": "Authentication credentials were not provided."})
                from app.routers.images import get_image_preprocessing
                parts = route_path.strip("/").split("/")
                case_id = parts[3]
                image_id = parts[5]
                res = get_image_preprocessing(case_id=case_id, image_id=image_id, current_user=current_user, db=self.db)
                return DirectTestResponse(200, res)
            elif "/images/" in route_path and route_path.endswith("/quality"):
                if not current_user:
                    return DirectTestResponse(401, {"detail": "Authentication credentials were not provided."})
                from app.routers.images import get_case_image_quality
                parts = route_path.strip("/").split("/")
                case_id = parts[3]
                image_id = parts[5]
                res = get_case_image_quality(case_id=case_id, image_id=image_id, current_user=current_user, db=self.db)
                return DirectTestResponse(200, res)
            elif route_path == "/api/v1/cases/stats/summary":
                if not current_user:
                    return DirectTestResponse(401, {"detail": "Authentication credentials were not provided."})
                from app.routers.cases import get_cases_stats_summary
                res = get_cases_stats_summary(current_user=current_user, db=self.db)
                return DirectTestResponse(200, res)
            elif route_path == "/api/v1/cases/admin/overview":
                if not current_user:
                    return DirectTestResponse(401, {"detail": "Authentication credentials were not provided."})
                from app.routers.cases import get_admin_overview
                res = get_admin_overview(current_user=current_user, db=self.db)
                return DirectTestResponse(200, res)
            elif route_path.endswith("/history"):
                if not current_user:
                    return DirectTestResponse(401, {"detail": "Authentication credentials were not provided."})
                from app.routers.cases import get_case_history
                parts = route_path.strip("/").split("/")
                case_id = parts[3]
                res = get_case_history(case_id=case_id, current_user=current_user, db=self.db)
                return DirectTestResponse(200, res)
            elif route_path.endswith("/report/pdf"):
                if not current_user:
                    return DirectTestResponse(401, {"detail": "Authentication credentials were not provided."})
                from app.routers.cases import download_case_pdf_report
                parts = route_path.strip("/").split("/")
                case_id = parts[3]
                res = download_case_pdf_report(case_id=case_id, current_user=current_user, db=self.db)
                return DirectTestResponse(200, res)
            elif route_path.startswith("/api/v1/cases/"):
                if not current_user:
                    return DirectTestResponse(401, {"detail": "Authentication credentials were not provided."})
                case_id = route_path.split("/")[-1]
                res = get_case(case_id=case_id, current_user=current_user, db=self.db)
                return DirectTestResponse(200, res)
            elif route_path == "/api/v1/cases":
                if not current_user:
                    return DirectTestResponse(401, {"detail": "Authentication credentials were not provided."})
                page = int(query.get("page", [1])[0])
                page_size = int(query.get("page_size", [20])[0])
                status_filter = query.get("status", [None])[0]
                res = list_cases(page=page, page_size=page_size, status_filter=status_filter, current_user=current_user, db=self.db)
                return DirectTestResponse(200, res)
            else:
                return DirectTestResponse(404, {"detail": "Endpoint not found"})
        except HTTPException as e:
            return DirectTestResponse(e.status_code, {"detail": e.detail})

    def post(
        self,
        path: str,
        json: Optional[Dict] = None,
        files: Optional[Dict] = None,
        data: Optional[Dict] = None,
        headers: Optional[Dict[str, str]] = None
    ):
        parsed = urllib.parse.urlparse(path)
        route_path = parsed.path
        current_user = self._resolve_user(headers)

        try:
            if route_path == "/api/v1/auth/login":
                req = LoginRequest(**(json or {}))
                res = login(credentials=req, db=self.db)
                return DirectTestResponse(200, res)

            elif route_path == "/api/v1/auth/register":
                from app.routers.auth import register
                from app.schemas.api_schemas import RegisterRequest
                req = RegisterRequest(**(json or {}))
                res = register(user_data=req, db=self.db)
                return DirectTestResponse(201, res)

            elif route_path == "/api/v1/cases/upload":
                if not current_user:
                    return DirectTestResponse(401, {"detail": "Authentication credentials were not provided."})
                if current_user.role.role_name not in ["CLINICIAN", "ADMIN"]:
                    return DirectTestResponse(403, {"detail": "Access denied. Insufficient permissions."})

                file_tuple = files["file"] if files and "file" in files else None
                if not file_tuple:
                    raise HTTPException(status_code=400, detail="Missing file in upload payload")

                filename = file_tuple[0]
                raw_bytes = file_tuple[1]
                buf = io.BytesIO(raw_bytes)
                upload_file = UploadFile(filename=filename, file=buf)

                d = data or {}
                res = upload_and_create_case(
                    file=upload_file,
                    case_number=d.get("case_number"),
                    patient_pseudo_id=d.get("patient_pseudo_id"),
                    anatomical_region=d.get("anatomical_region", "UNSPECIFIED"),
                    diameter_mm=float(d["diameter_mm"]) if "diameter_mm" in d and d["diameter_mm"] is not None else None,
                    elevation=bool(d.get("elevation", False)),
                    itch=bool(d.get("itch", False)),
                    grew=bool(d.get("grew", False)),
                    hurt=bool(d.get("hurt", False)),
                    changed=bool(d.get("changed", False)),
                    bleed=bool(d.get("bleed", False)),
                    clinical_notes=d.get("clinical_notes"),
                    current_user=current_user,
                    db=self.db
                )
                return DirectTestResponse(201, res)

            elif route_path == "/api/v1/cases":
                if not current_user:
                    return DirectTestResponse(401, {"detail": "Authentication credentials were not provided."})
                if current_user.role.role_name not in ["CLINICIAN", "ADMIN"]:
                    return DirectTestResponse(403, {"detail": "Access denied. Insufficient permissions."})
                payload = CaseCreate(**json)
                res = create_case(payload=payload, current_user=current_user, db=self.db)
                return DirectTestResponse(201, res)

            elif "/images/" in route_path and route_path.endswith("/preprocess"):
                if not current_user:
                    return DirectTestResponse(401, {"detail": "Authentication credentials were not provided."})
                from app.routers.images import preprocess_case_image
                parts = route_path.strip("/").split("/")
                case_id = parts[3]
                image_id = parts[5]
                res = preprocess_case_image(case_id=case_id, image_id=image_id, current_user=current_user, db=self.db)
                return DirectTestResponse(200, res)

            elif "/images/upload" in route_path:
                if not current_user:
                    return DirectTestResponse(401, {"detail": "Authentication credentials were not provided."})
                if current_user.role.role_name not in ["CLINICIAN", "ADMIN"]:
                    return DirectTestResponse(403, {"detail": "Access denied. Insufficient permissions."})

                parts = route_path.strip("/").split("/")
                case_id = parts[3]

                file_tuple = files["file"] if files and "file" in files else None
                if not file_tuple:
                    raise HTTPException(status_code=400, detail="Missing file in upload payload")

                filename = file_tuple[0]
                raw_bytes = file_tuple[1]
                buf = io.BytesIO(raw_bytes)
                upload_file = UploadFile(filename=filename, file=buf)

                region = data.get("anatomical_region") if data else None
                res = upload_case_image(case_id=case_id, file=upload_file, anatomical_region=region, current_user=current_user, db=self.db)
                return DirectTestResponse(201, res)

            elif "/images/quality-check" in route_path:
                if not current_user:
                    return DirectTestResponse(401, {"detail": "Authentication credentials were not provided."})
                from app.routers.images import check_image_quality_endpoint
                file_tuple = files["file"] if files and "file" in files else None
                if not file_tuple:
                    raise HTTPException(status_code=400, detail="Missing file in upload payload")
                filename = file_tuple[0]
                raw_bytes = file_tuple[1]
                buf = io.BytesIO(raw_bytes)
                upload_file = UploadFile(filename=filename, file=buf)
                res = check_image_quality_endpoint(file=upload_file, current_user=current_user)
                return DirectTestResponse(200, res)

            elif route_path.endswith("/analyze"):
                if not current_user:
                    return DirectTestResponse(401, {"detail": "Authentication credentials were not provided."})
                from app.routers.cases import analyze_case
                parts = route_path.strip("/").split("/")
                case_id = parts[3]
                res = analyze_case(case_id=case_id, current_user=current_user, db=self.db)
                return DirectTestResponse(200, res)

            elif route_path.endswith("/review"):
                if not current_user:
                    return DirectTestResponse(401, {"detail": "Authentication credentials were not provided."})
                from app.routers.cases import submit_case_review
                from app.schemas.api_schemas import ClinicalReviewRequest
                parts = route_path.strip("/").split("/")
                case_id = parts[3]
                req = ClinicalReviewRequest(**(json or {}))
                res = submit_case_review(case_id=case_id, payload=req, current_user=current_user, db=self.db)
                return DirectTestResponse(201, res)
            else:
                return DirectTestResponse(404, {"detail": "Endpoint not found"})
        except HTTPException as e:
            return DirectTestResponse(e.status_code, {"detail": e.detail})

@pytest.fixture
def client(db_session):
    return DirectFastAPITestClient(db_session)

@pytest.fixture
def clinician_auth_headers(client):
    """Logs in as dr_smith (CLINICIAN) and returns Bearer token header."""
    login_resp = client.post("/api/v1/auth/login", json={
        "username": "dr_smith",
        "password": "ClinicianPass123!"
    })
    token = login_resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}

@pytest.fixture
def other_clinician_auth_headers(client):
    """Logs in as dr_jones (second CLINICIAN) for ownership isolation testing."""
    login_resp = client.post("/api/v1/auth/login", json={
        "username": "dr_jones",
        "password": "ClinicianPass123!"
    })
    token = login_resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}

@pytest.fixture
def admin_auth_headers(client):
    """Logs in as admin (ADMIN) and returns Bearer token header."""
    login_resp = client.post("/api/v1/auth/login", json={
        "username": "admin",
        "password": "AdminPassword123!"
    })
    token = login_resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}

@pytest.fixture
def auditor_auth_headers(client):
    """Logs in as auditor_doe (AUDITOR) and returns Bearer token header."""
    login_resp = client.post("/api/v1/auth/login", json={
        "username": "auditor_doe",
        "password": "AuditorPass123!"
    })
    token = login_resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}

@pytest.fixture
def sample_png_bytes():
    import numpy as np
    import cv2
    arr = np.full((256, 256, 3), 140, dtype=np.uint8)
    cv2.circle(arr, (128, 128), 50, (70, 50, 40), -1)
    noise = np.random.RandomState(42).randint(-25, 25, (256, 256, 3)).astype(np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    success, encoded = cv2.imencode(".png", arr)
    return encoded.tobytes()

@pytest.fixture
def sample_jpeg_bytes():
    import numpy as np
    import cv2
    arr = np.full((300, 300, 3), 140, dtype=np.uint8)
    cv2.circle(arr, (150, 150), 60, (70, 50, 40), -1)
    noise = np.random.RandomState(42).randint(-25, 25, (300, 300, 3)).astype(np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    success, encoded = cv2.imencode(".jpg", arr)
    return encoded.tobytes()

@pytest.fixture
def tiny_image_bytes():
    buf = io.BytesIO()
    img = Image.new("RGB", (32, 32), color=(200, 200, 200))
    img.save(buf, format="PNG")
    return buf.getvalue()
