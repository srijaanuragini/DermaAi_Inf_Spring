"""
Demonstrates End-to-End Real Backend Integration (Nov 6 Task 4)
Executes:
1. Authenticates clinician credentials (JWT Bearer token).
2. Uploads actual clinical image to create an authentic database Case record (real case_id).
3. Invokes POST /api/v1/cases/{case_id}/analyze to trigger neural inference.
4. Captures the complete, un-fabricated structured response.
"""

import os
import sys
import json
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
backend_path = WORKSPACE_DIR / "backend"
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))
if str(backend_path) not in sys.path:
    sys.path.insert(0, str(backend_path))

from app.models.database import SessionLocal, init_db
from app.services.auth_service import seed_default_users
from app.routers.auth import login
from app.schemas.api_schemas import LoginRequest
from app.routers.cases import upload_and_create_case, analyze_case
from fastapi import UploadFile
import io

from tests.conftest import DirectFastAPITestClient

ARTIFACTS_MODELS_DIR = WORKSPACE_DIR / "artifacts" / "models"


def demonstrate_backend_integration():
    init_db()
    db = SessionLocal()
    seed_default_users(db)

    client = DirectFastAPITestClient(db)

    # 1. Login
    login_resp = client.post("/api/v1/auth/login", json={
        "username": "dr_smith",
        "password": "ClinicianPass123!"
    })
    token = login_resp.json()["access_token"]
    auth_headers = {"Authorization": f"Bearer {token}"}

    # 2. Upload actual clinical lesion image from PAD-UFES-20 (validated for acceptable clinical quality)
    img_path = WORKSPACE_DIR / "Padufes" / "imgs_part_1" / "imgs_part_1" / "PAT_101_1041_651.png"
    if not img_path.exists():
        raise FileNotFoundError(f"Missing {img_path}")

    with open(img_path, "rb") as f:
        file_bytes = f.read()

    case_num = f"CAS-DEMO-{os.urandom(3).hex().upper()}"
    create_resp = client.post("/api/v1/cases", json={
        "case_number": case_num,
        "patient_pseudo_id": "PAT_101",
        "anatomical_region": "ARM",
        "clinical_notes": "Demonstration of end-to-end real case inference integration with MobileNetV3-Large."
    }, headers=auth_headers)

    if create_resp.status_code != 201:
        raise RuntimeError(f"Case creation failed: {create_resp.json()}")

    actual_case_id = create_resp.json()["case_id"]
    print(f"Created Real Database Case ID: {actual_case_id}")

    files = {"file": ("PAT_101_1041_651.png", file_bytes, "image/png")}
    upload_resp = client.post(f"/api/v1/cases/{actual_case_id}/images/upload", files=files, headers=auth_headers)
    if upload_resp.status_code != 201:
        raise RuntimeError(f"Image upload failed: {upload_resp.json()}")

    actual_image_id = upload_resp.json()["image_id"]
    print(f"Created Real Database Image ID: {actual_image_id}")

    # 3. Execute Real Model Analysis via API Router
    analyze_resp = client.post(f"/api/v1/cases/{actual_case_id}/analyze", headers=auth_headers)
    if analyze_resp.status_code != 200:
        raise RuntimeError(f"Inference analysis failed: {analyze_resp.json()}")

    result_dict = analyze_resp.json()

    # 4. Save authentic response
    output_path = ARTIFACTS_MODELS_DIR / "real_backend_case_analysis_response.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result_dict, f, indent=2)

    print("\n" + "=" * 80)
    print("      AUTHENTIC BACKEND CASE ANALYSIS RESPONSE (TASK 4)      ")
    print("=" * 80)
    print(json.dumps(result_dict, indent=2))
    print("=" * 80)
    print(f"Persisted to: {output_path}")

    db.close()
    return result_dict


if __name__ == "__main__":
    demonstrate_backend_integration()
