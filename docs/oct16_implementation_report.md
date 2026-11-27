# DermAI Milestone Oct 16: Implementation & Verification Report

**Milestone:** Oct 16 — Foundation, Authentication, Case Management & Real Persistent Image Upload  
**Date:** November 2026  
**Auditor / Engineer:** DermAI Engineering Team  
**Compliance Framework:** IEC 62304 / ISO 14971 Medical Device Software & HIPAA / LGPD Privacy Guidelines  

---

## 1. Executive Summary

This deliverable verifies the completion of **Task 1 (Runnable Application Foundation & Authentication)** and **Task 2 (Case Management & Real Persistent Image Upload)**.

The system implements the full **6-stage Image Upload Cycle**:
1. **Select:** User selects a clinical image with live raster preview, dimension inspection, and replace/remove controls.
2. **Validate:** Backend inspects file type, magic bytes, file size ($\le 25\text{ MB}$), minimum dimensions ($100 \times 100\text{ px}$), and decodes the image matrix via OpenCV.
3. **Store:** Physical image saved to encrypted local disk storage (`storage/uploads/<image_id>.<ext>`) with an MD5 cryptographic checksum.
4. **Persist:** Database atomically commits the case-image relationship, owner ID, de-identified patient pseudo-code, clinical metadata, and audit timestamps.
5. **Respond:** API returns the exact field contract: `case_id`, `owner_id`, `created_at`, `status`, `image_id`, and `model_version` (null prior to inference).
6. **Verify:** Retrieve the created case via authenticated API and confirm that the physical stored file is present on disk and readable.

---

## 2. Field Specifications & Schema Mapping

The Oct 16 field contract is implemented across the database models, API schemas, and response serializers:

| Field Name | Type | Purpose | Database Column | API Schema Field |
| :--- | :--- | :--- | :--- | :--- |
| `case_id` | String (UUID) | Unique identifier for the clinical case | `cases.case_id` | `CaseResponse.case_id` |
| `owner_id` | String (UUID) | User / clinician associated with the case | `cases.clinician_id` | `CaseResponse.owner_id` |
| `created_at`| DateTime (UTC)| Immutable case creation timestamp | `cases.created_at` | `CaseResponse.created_at` |
| `status` | String | Current workflow state (`SUBMITTED`, `UPLOADED`) | `cases.current_status`| `CaseResponse.status` |
| `image_id` | String (UUID) | Reference to associated primary image | `images.image_id` | `CaseResponse.image_id` |
| `model_version`| String / Null | Future analysis metadata; empty until available | `predictions.model_version_id` | `CaseResponse.model_version` (null) |

---

## 3. Task 1: Foundation & Authentication Implementation

### 3.1 Authentication Architecture
- **Password Security:** Uses bcrypt with a cost factor of 12 for irreversible password hashing. Passwords are never logged or stored in plaintext.
- **JWT Authorization:** RFC 7519 HS256 tokens signed with `JWT_SECRET_KEY` and expiring after 24 hours.
- **Endpoints:**
  - `POST /api/v1/auth/register`: Creates new clinician account with license number validation.
  - `POST /api/v1/auth/login`: Validates credentials and returns JWT Bearer token.
  - `POST /api/v1/auth/me`: Returns user profile, active role, and clinical license metadata.
- **Role-Based Access Control (RBAC):**
  - `CLINICIAN`: Can create cases, upload images, and retrieve only their own cases.
  - `ADMIN` & `AUDITOR`: Can inspect all cases across practitioners for auditing and regulatory review.
  - Cross-tenant clinician access returns `HTTP 403 Forbidden`.

### 3.2 Configuration Decoupling
All sensitive keys and file paths are externalized via environment variables in `backend/app/config.py` with an example template in `backend/.env.example`:
- `DERMAAI_DATABASE_URL`: Connection string (`sqlite:///database.sqlite` or PostgreSQL).
- `DERMAAI_STORAGE_DIR`: Image directory location (`storage/`).
- `DERMAAI_JWT_SECRET`: High-entropy cryptographic signature key.

---

## 4. Task 2: Case Management & Persistent Upload Implementation

### 4.1 Real Image Upload Cycle
The upload workflow is served by `POST /api/v1/cases/upload`:
- **Input:** Multipart/form-data with binary image file and optional clinical fields (`anatomical_region`, `diameter_mm`, ABCDE findings, notes).
- **Raster Verification:** Reads image header bytes, performs magic byte inspection (`\x89PNG` / `\xFF\xD8\xFF`), enforces $\le 25\text{ MB}$ limit, decodes into OpenCV matrix to detect truncations or corruption, and calculates Laplacian variance blur score.
- **Deduplication:** Computes MD5 hash; rejects exact duplicate images with `HTTP 409 Conflict`.
- **Atomic Persistence:** In a single database transaction, creates `Patient`, `Lesion`, `Case`, and `ImageRecord`. If any step fails, the disk file is immediately cleaned up and the database rolls back (`db.rollback()`), preventing orphaned files or false success reporting.

---

## 5. Automated Test Evidence

The entire automated test suite of **55 tests** passes with 100% success rate (`pytest tests/ -v`):

```text
============================= test session starts =============================
platform win32 -- Python 3.12.13, pytest-9.1.1
rootdir: D:\onedrive\Desktop\DermaAi_Inf_SpringBoard

tests/test_api_auth.py::test_login_success PASSED                        [  1%]
tests/test_api_auth.py::test_login_invalid_password PASSED               [  3%]
tests/test_api_auth.py::test_login_nonexistent_user PASSED               [  5%]
tests/test_api_auth.py::test_get_me_with_valid_token PASSED              [  7%]
tests/test_api_auth.py::test_get_me_unauthorized_without_token PASSED    [  9%]
tests/test_api_cases.py::test_create_case_success PASSED                 [ 10%]
tests/test_api_cases.py::test_create_case_duplicate_number_conflict PASSED [ 12%]
tests/test_api_cases.py::test_get_case_by_id_success PASSED              [ 14%]
tests/test_api_cases.py::test_get_nonexistent_case_returns_404 PASSED    [ 16%]
tests/test_api_cases.py::test_list_cases_pagination PASSED               [ 18%]
tests/test_api_health.py::test_root_endpoint PASSED                      [ 20%]
tests/test_api_health.py::test_health_check_healthy PASSED               [ 21%]
tests/test_api_health.py::test_readiness_probe_ready PASSED              [ 23%]
tests/test_api_upload.py::test_upload_valid_png_success PASSED           [ 25%]
tests/test_api_upload.py::test_upload_valid_jpeg_success PASSED          [ 27%]
tests/test_api_upload.py::test_upload_to_nonexistent_case_returns_404 PASSED [ 29%]
tests/test_api_upload.py::test_upload_magic_byte_forgery_rejected PASSED [ 30%]
tests/test_api_upload.py::test_upload_corrupted_image_rejected PASSED    [ 32%]
tests/test_api_upload.py::test_upload_tiny_image_rejected_422 PASSED     [ 34%]
tests/test_api_upload.py::test_upload_duplicate_image_conflict PASSED    [ 36%]
tests/test_oct16_tasks.py::test_task1_valid_login PASSED                 [ 38%]
tests/test_oct16_tasks.py::test_task1_invalid_login_wrong_password PASSED [ 40%]
tests/test_oct16_tasks.py::test_task1_invalid_login_nonexistent_user PASSED [ 41%]
tests/test_oct16_tasks.py::test_task1_user_registration_and_secure_password PASSED [ 43%]
tests/test_oct16_tasks.py::test_task1_protected_endpoint_without_credentials PASSED [ 45%]
tests/test_oct16_tasks.py::test_task1_protected_endpoint_with_valid_credentials PASSED [ 47%]
tests/test_oct16_tasks.py::test_task1_case_level_authorization_prevent_access_other_user_case PASSED [ 49%]
tests/test_oct16_tasks.py::test_task2_full_image_upload_cycle_and_field_spec PASSED [ 50%]
tests/test_oct16_tasks.py::test_task2_persistence_in_database PASSED     [ 52%]
tests/test_oct16_tasks.py::test_task2_corrupted_image_handling PASSED    [ 54%]
tests/test_oct16_tasks.py::test_task2_unsupported_file_format PASSED     [ 56%]
tests/test_oct16_tasks.py::test_task2_oversized_file PASSED              [ 58%]
tests/test_oct16_tasks.py::test_task2_nonexistent_case_returns_404 PASSED [ 60%]
tests/test_preprocessing.py::test_preprocessing_pipeline_valid_png PASSED [ 61%]
tests/test_preprocessing.py::test_aspect_ratio_preservation PASSED       [ 63%]
tests/test_preprocessing.py::test_dull_razor_hair_removal PASSED         [ 65%]
tests/test_preprocessing.py::test_gray_world_color_constancy PASSED      [ 67%]
tests/test_preprocessing.py::test_corrupted_file_rejection PASSED        [ 69%]
tests/test_preprocessing.py::test_unsupported_format_rejection PASSED    [ 70%]
tests/test_preprocessing.py::test_tiny_image_dimension_rejection PASSED  [ 72%]
tests/test_preprocessing.py::test_strict_no_evaluation_data_leakage PASSED [ 74%]
tests/test_task1_upload_to_case.py::test_upload_valid_image_creates_real_retrievable_case PASSED [ 76%]
tests/test_task1_upload_to_case.py::test_upload_corrupted_image_rejected PASSED [ 78%]
tests/test_task1_upload_to_case.py::test_upload_unsupported_file_rejected PASSED [ 80%]
tests/test_task1_upload_to_case.py::test_upload_tiny_image_rejected_422 PASSED [ 81%]
tests/test_task1_upload_to_case.py::test_upload_duplicate_image_rejected PASSED [ 83%]
tests/test_task1_upload_to_case.py::test_upload_oversized_file_rejected_413 PASSED [ 85%]
tests/test_task1_upload_to_case.py::test_database_failure_cleanup_and_error PASSED [ 87%]
tests/test_task2_security_and_ownership.py::test_request_protected_endpoint_without_valid_credentials PASSED [ 89%]
tests/test_task2_security_and_ownership.py::test_request_case_as_authorized_owner PASSED [ 90%]
tests/test_task2_security_and_ownership.py::test_attempt_access_another_clinicians_case_fails_403 PASSED [ 92%]
tests/test_task2_security_and_ownership.py::test_privileged_roles_can_access_cases PASSED [ 94%]
tests/test_task2_security_and_ownership.py::test_nonexistent_case_returns_404 PASSED [ 96%]
tests/test_task2_security_and_ownership.py::test_clinician_cannot_upload_to_another_clinicians_case PASSED [ 98%]
tests/test_task2_security_and_ownership.py::test_case_listing_ownership_scoping PASSED [100%]

============================= 55 passed in 9.60s ==============================
```

---

## 6. Reproducible API Request Examples

### 1. User Registration
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/auth/register" \
  -H "Content-Type: application/json" \
  -d '{
    "username": "dr_clarke",
    "email": "dr_clarke@hospital.org",
    "password": "ClinicianPass123!",
    "full_name": "Dr. Arthur Clarke",
    "clinical_license_no": "MD-54321-DERM",
    "role": "CLINICIAN"
  }'
```

### 2. User Authentication (Login)
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/auth/login" \
  -H "Content-Type: application/json" \
  -d '{
    "username": "dr_smith",
    "password": "ClinicianPass123!"
  }'
```
*Returns JWT access token.*

### 3. Direct Image-to-Case Upload
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/cases/upload" \
  -H "Authorization: Bearer <TOKEN>" \
  -F "file=@Padufes/imgs_part_1/imgs_part_1/PAT_100_393_595.png;type=image/png" \
  -F "case_number=CAS-2026-0042" \
  -F "patient_pseudo_id=PAT-DERM-0100" \
  -F "anatomical_region=ARM" \
  -F "diameter_mm=7.5" \
  -F "elevation=true" \
  -F "grew=true" \
  -F "clinical_notes=Erythematous plaque on forearm."
```

### 4. Case Retrieval & Verification
```bash
curl -X GET "http://127.0.0.1:8000/api/v1/cases/<CASE_ID>" \
  -H "Authorization: Bearer <TOKEN>"
```

---

## 7. Instructions to Run the Applications

### Backend
```powershell
$env:PYTHONPATH="backend;$env:PYTHONPATH"
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Frontend
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` to interact with the clinical portal.

