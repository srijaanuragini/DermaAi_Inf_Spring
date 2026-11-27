"""
DermAI Oct 16 Milestone Verification Test Suite
Tests Task 1 (Application Foundation & Authentication) and Task 2 (Case Management & Persistent Real Image Upload).
Uses established DirectFastAPITestClient harness from conftest.py.
"""

import os
import io
import uuid
import pytest
from PIL import Image

from app.models.database import User, Case, ImageRecord
from app.services.auth_service import AuthService
from app.config import BASE_DIR, settings

def create_unique_image_bytes(width=220, height=220, color=(160, 95, 75), img_format="PNG"):
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format=img_format)
    return buf.getvalue()

# ==============================================================================
# TASK 1: APPLICATION FOUNDATION & AUTHENTICATION VALIDATION
# ==============================================================================

def test_task1_valid_login(client):
    """Test valid login returns Bearer JWT and user details."""
    res = client.post("/api/v1/auth/login", json={"username": "dr_smith", "password": "ClinicianPass123!"})
    assert res.status_code == 200
    data = res.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert data["username"] == "dr_smith"
    assert data["role"] == "CLINICIAN"

def test_task1_invalid_login_wrong_password(client):
    """Test invalid password returns 401 Unauthorized."""
    res = client.post("/api/v1/auth/login", json={"username": "dr_smith", "password": "WrongPassword!"})
    assert res.status_code == 401
    assert "Incorrect username or password" in res.json()["detail"]

def test_task1_invalid_login_nonexistent_user(client):
    """Test nonexistent username returns 401 Unauthorized."""
    res = client.post("/api/v1/auth/login", json={"username": "ghost_doctor", "password": "AnyPassword123!"})
    assert res.status_code == 401

def test_task1_user_registration_and_secure_password(client, db_session):
    """Test user registration flow and ensure password is never stored in plaintext."""
    unique_user = f"clinician_{uuid.uuid4().hex[:6]}"
    res = client.post("/api/v1/auth/register", json={
        "username": unique_user,
        "email": f"{unique_user}@dermhospital.org",
        "password": "SecurePassword2026!",
        "full_name": "Dr. Registered Clinician",
        "clinical_license_no": "LIC-998877",
        "role": "CLINICIAN"
    })
    assert res.status_code == 201
    data = res.json()
    assert data["username"] == unique_user
    assert data["role"] == "CLINICIAN"

    # Verify password hash in database
    user = db_session.query(User).filter(User.username == unique_user).first()
    assert user is not None
    assert user.password_hash != "SecurePassword2026!"
    assert user.password_hash.startswith("$2b$") or len(user.password_hash) > 50
    assert AuthService.verify_password("SecurePassword2026!", user.password_hash)

    # Verify login with newly registered credentials
    login_res = client.post("/api/v1/auth/login", json={
        "username": unique_user,
        "password": "SecurePassword2026!"
    })
    assert login_res.status_code == 200
    assert "access_token" in login_res.json()

def test_task1_protected_endpoint_without_credentials(client):
    """Test protected endpoints return 401 when no token is supplied."""
    res = client.get("/api/v1/cases")
    assert res.status_code == 401

def test_task1_protected_endpoint_with_valid_credentials(client, clinician_auth_headers):
    """Test protected endpoints succeed with valid credentials."""
    res = client.get("/api/v1/cases", headers=clinician_auth_headers)
    assert res.status_code == 200
    assert "cases" in res.json()

def test_task1_case_level_authorization_prevent_access_other_user_case(
    client, clinician_auth_headers, other_clinician_auth_headers
):
    """Test clinician cannot access another clinician's case (403 Forbidden)."""
    # Clinician 1 uploads a case
    img_bytes = create_unique_image_bytes(width=150, height=150, color=(110, 140, 200))
    files = {"file": ("c1_lesion.png", img_bytes, "image/png")}
    data = {"case_number": f"CAS-AUTH-{uuid.uuid4().hex[:6]}"}
    upload_res = client.post("/api/v1/cases/upload", headers=clinician_auth_headers, files=files, data=data)
    assert upload_res.status_code == 201
    case_id = upload_res.json()["case_id"]

    # Clinician 1 accesses their own case (succeeds 200)
    owner_get = client.get(f"/api/v1/cases/{case_id}", headers=clinician_auth_headers)
    assert owner_get.status_code == 200
    assert owner_get.json()["case_id"] == case_id

    # Clinician 2 attempts to access Clinician 1's case (denied 403)
    unauthorized_get = client.get(f"/api/v1/cases/{case_id}", headers=other_clinician_auth_headers)
    assert unauthorized_get.status_code == 403
    assert "Access denied" in unauthorized_get.json()["detail"]


# ==============================================================================
# TASK 2: CASE MANAGEMENT & PERSISTENT REAL IMAGE UPLOAD VALIDATION
# ==============================================================================

def test_task2_full_image_upload_cycle_and_field_spec(client, clinician_auth_headers):
    """
    Validates complete 6-stage image upload cycle:
    1. Select & preview
    2. Validate
    3. Store
    4. Persist
    5. Respond with exact fields: case_id, owner_id, created_at, status, image_id, model_version
    6. Verify retrieved case and physical file presence
    """
    img_bytes = create_unique_image_bytes(width=280, height=220, color=(140, 75, 55), img_format="JPEG")
    unique_case_num = f"CAS-CYCLE-{uuid.uuid4().hex[:6]}"
    patient_code = f"PAT-CYCLE-{uuid.uuid4().hex[:4]}"

    files = {"file": ("cycle_lesion.jpg", img_bytes, "image/jpeg")}
    data = {
        "case_number": unique_case_num,
        "patient_pseudo_id": patient_code,
        "anatomical_region": "BACK",
        "diameter_mm": "8.5",
        "elevation": True,
        "itch": False,
        "grew": True,
        "changed": True,
        "bleed": False,
        "hurt": False,
        "clinical_notes": "Cycle verification lesion test."
    }

    # Step 5: Respond
    res = client.post("/api/v1/cases/upload", headers=clinician_auth_headers, files=files, data=data)
    assert res.status_code == 201
    upload_data = res.json()

    # Verify exact required fields
    assert "case_id" in upload_data and upload_data["case_id"]
    assert "owner_id" in upload_data and upload_data["owner_id"]
    assert "created_at" in upload_data and upload_data["created_at"]
    assert upload_data["status"] == "UPLOADED"
    assert "image_id" in upload_data and upload_data["image_id"]
    assert upload_data.get("model_version") is None  # empty until analysis available

    case_id = upload_data["case_id"]
    image_id = upload_data["image_id"]
    storage_path = upload_data["storage_path"]

    # Step 6: Verify physical file presence on disk
    abs_storage_path = os.path.join(BASE_DIR, storage_path)
    assert os.path.exists(abs_storage_path), f"File {abs_storage_path} must exist on disk"
    assert os.path.getsize(abs_storage_path) == len(img_bytes)

    # Step 6b: Retrieve case and confirm matching records
    retrieved = client.get(f"/api/v1/cases/{case_id}", headers=clinician_auth_headers)
    assert retrieved.status_code == 200
    case_data = retrieved.json()
    assert case_data["case_id"] == case_id
    assert case_data["owner_id"] == upload_data["owner_id"]
    assert case_data["status"] == "SUBMITTED"
    assert case_data["image_id"] == image_id
    assert case_data["model_version"] is None
    assert len(case_data["images"]) == 1
    assert case_data["images"][0]["image_id"] == image_id
    assert case_data["images"][0]["analysis_status"] == "UPLOADED"

def test_task2_persistence_in_database(client, clinician_auth_headers, db_session):
    """Verifies that case record and image reference persist in database."""
    img_bytes = create_unique_image_bytes(width=210, height=210, color=(170, 85, 65))
    files = {"file": ("persistent_lesion.png", img_bytes, "image/png")}
    data = {"case_number": f"CAS-PERSIST-{uuid.uuid4().hex[:6]}"}

    upload_res = client.post("/api/v1/cases/upload", headers=clinician_auth_headers, files=files, data=data)
    assert upload_res.status_code == 201
    case_id = upload_res.json()["case_id"]

    persisted_case = db_session.query(Case).filter(Case.case_id == case_id).first()
    assert persisted_case is not None
    assert persisted_case.case_id == case_id
    assert len(persisted_case.images) == 1
    persisted_img = persisted_case.images[0]
    assert persisted_img.analysis_status == "UPLOADED"
    assert os.path.exists(os.path.join(BASE_DIR, persisted_img.storage_path))

def test_task2_corrupted_image_handling(client, clinician_auth_headers):
    """Test corrupted bytes fail validation with 400 or 415."""
    corrupt_bytes = b"NOT_A_VALID_IMAGE_HEADER_DATA_123456789"
    files = {"file": ("corrupt.png", corrupt_bytes, "image/png")}
    res = client.post("/api/v1/cases/upload", headers=clinician_auth_headers, files=files)
    assert res.status_code in [400, 415]
    assert "Unsupported file format" in res.json()["detail"] or "Corrupted" in res.json()["detail"]

def test_task2_unsupported_file_format(client, clinician_auth_headers):
    """Test unsupported format (e.g. PDF) fails with 415 Unsupported Media Type."""
    pdf_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj"
    files = {"file": ("document.pdf", pdf_bytes, "application/pdf")}
    res = client.post("/api/v1/cases/upload", headers=clinician_auth_headers, files=files)
    assert res.status_code == 415
    assert "Unsupported file format" in res.json()["detail"]

def test_task2_oversized_file(client, clinician_auth_headers):
    """Test oversized file (>25 MB) fails with 413 Payload Too Large."""
    fake_oversized = b"0" * (25 * 1024 * 1024 + 1024)
    files = {"file": ("huge.png", fake_oversized, "image/png")}
    res = client.post("/api/v1/cases/upload", headers=clinician_auth_headers, files=files)
    assert res.status_code == 413
    assert "exceeds maximum allowed limit" in res.json()["detail"]

def test_task2_nonexistent_case_returns_404(client, clinician_auth_headers):
    """Test querying nonexistent case returns 404."""
    res = client.get("/api/v1/cases/00000000-0000-0000-0000-000000000000", headers=clinician_auth_headers)
    assert res.status_code == 404
