# DermAI Clinical Decision Support System — Frontend Integration API Contract

**Service Version:** `1.0.0`  
**Base URL:** `http://localhost:8000` (Local Dev) / `https://api.dermai.org` (Production)  
**API Prefix:** `/api/v1`  
**Interactive Documentation:** [http://localhost:8000/docs](http://localhost:8000/docs) (Swagger UI) | [http://localhost:8000/redoc](http://localhost:8000/redoc) (ReDoc)  
**OpenAPI Specification:** [http://localhost:8000/openapi.json](http://localhost:8000/openapi.json)  

---

## 1. Authentication & Security Model

All case management and image ingestion endpoints require an **RFC 7519 HS256 Bearer JWT** in the standard HTTP `Authorization` header:

```http
Authorization: Bearer <access_token>
```

### Pre-Provisioned Test Accounts
The database is pre-seeded with active test accounts for each role:

| Username | Password | Role | Clinical Access Scope |
| :--- | :--- | :---: | :--- |
| `dr_smith` | `ClinicianPass123!` | `CLINICIAN` | Primary examining dermatologist (owns Case A) |
| `dr_jones` | `ClinicianPass123!` | `CLINICIAN` | Second dermatologist (for cross-access testing) |
| `admin` | `AdminPassword123!` | `ADMIN` | System administrator (unrestricted access) |
| `dr_patel` | `PathologistPass123!` | `PATHOLOGIST` | Enters biopsy pathology reviews |
| `auditor_doe` | `AuditorPass123!` | `AUDITOR` | Read-only regulatory compliance auditor |

---

## 2. Standardized Error Contract

All error responses across all endpoints adhere to this uniform structure:

```json
{
  "error_code": "HTTP_403",
  "detail": "Access denied. You do not have permission to view clinical cases belonging to other practitioners.",
  "path": "/api/v1/cases/797ae0d3-6184-4c03-ba60-babba66f6143",
  "timestamp": "2026-11-03T15:30:00.123456Z"
}
```

| HTTP Status | Error Code | Trigger Condition |
| :---: | :--- | :--- |
| **`400 Bad Request`** | `HTTP_400` | Corrupted image file, truncated raster, or malformed payload. |
| **`401 Unauthorized`** | `HTTP_401` | Missing, expired, or signature-invalid Bearer token. |
| **`403 Forbidden`** | `HTTP_403` | User lacks role permission or attempts to access another clinician's case. |
| **`404 Not Found`** | `HTTP_404` | The requested `case_id` or resource does not exist. |
| **`409 Conflict`** | `HTTP_409` | Duplicate image (matching MD5 hash) or duplicate `case_number`. |
| **`413 Payload Too Large`**| `HTTP_413` | Upload file exceeds maximum allowed threshold (25 MB). |
| **`415 Unsupported Media`**| `HTTP_415` | Magic byte verification failed (file is not genuine PNG or JPEG). |
| **`422 Unprocessable`** | `VALIDATION_ERROR` | Schema validation error or image resolution $< 100 \times 100$ px. |
| **`500 Internal Error`** | `INTERNAL_SERVER_ERROR` | Server-side storage or database transaction failure. |

---

## 3. Core API Endpoints

### 3.1 Authenticate Clinician / Login
Authenticates user credentials and returns an access token.

* **Method / Route:** `POST /api/v1/auth/login`
* **Content-Type:** `application/json`
* **Authentication:** None (Public)

#### Request Body:
```json
{
  "username": "dr_smith",
  "password": "ClinicianPass123!"
}
```

#### Response (`200 OK`):
```json
{
  "access_token": "eyJhbGciOiAiSFMyNTYiLCAidHlwIjogIkpXVCJ9...",
  "token_type": "bearer",
  "expires_in_seconds": 86400,
  "user_id": "8b51d1e6-3f59-4d61-b5f7-920f5bca9e02",
  "username": "dr_smith",
  "role": "CLINICIAN",
  "full_name": "Dr. Sarah Smith"
}
```

---

### 3.2 Direct Image Upload-to-Case Workflow (Task 1)
Uploads a lesion image, validates raster integrity, stores raw file, and creates a real retrievable Case entity in a single atomic transaction.

* **Method / Route:** `POST /api/v1/cases/upload`
* **Content-Type:** `multipart/form-data`
* **Authentication:** Required (`CLINICIAN` or `ADMIN`)

#### Request Fields:
| Field | Type | Required | Description | Example |
| :--- | :---: | :---: | :--- | :--- |
| `file` | `Binary File` | **Yes** | Dermatological image (`.png`, `.jpg`, `.jpeg`) | `lesion_photo.png` |
| `case_number` | `String` | No | Unique encounter identifier (auto-generated if omitted) | `CAS-2026-0042` |
| `patient_pseudo_id` | `String` | No | Anonymized patient code (auto-generated if omitted) | `PAT_1516` |
| `anatomical_region` | `String` | No | Lesion site (`FACE`, `NOSE`, `FOREARM`, `BACK`, etc.) | `FOREARM` |
| `diameter_mm` | `Float` | No | Measured lesion diameter in millimeters | `14.5` |
| `elevation` | `Boolean` | No | Palpable / raised lesion (`true`/`false`) | `true` |
| `itch` | `Boolean` | No | Pruritic sensation (`true`/`false`) | `false` |
| `grew` | `Boolean` | No | Recent expansion reported (`true`/`false`) | `true` |
| `hurt` | `Boolean` | No | Pain or tenderness (`true`/`false`) | `false` |
| `changed` | `Boolean` | No | Color or boundary alteration (`true`/`false`) | `true` |
| `bleed` | `Boolean` | No | Spontaneous bleeding (`true`/`false`) | `false` |
| `clinical_notes` | `String` | No | Examining practitioner notes | `Asymmetric pigmented papule` |

#### Response (`201 Created`):
```json
{
  "case_id": "c731e809-586e-44c1-8418-5ec97d1b3e94",
  "case_number": "CAS-2026-0042",
  "patient_pseudo_id": "PAT_1516",
  "clinician_id": "8b51d1e6-3f59-4d61-b5f7-920f5bca9e02",
  "clinician_username": "dr_smith",
  "image_id": "b17f8a92-9844-48f8-b8ce-e1a5f629c4e2",
  "storage_path": "storage/uploads/b17f8a92-9844-48f8-b8ce-e1a5f629c4e2.png",
  "original_filename": "lesion_photo.png",
  "mime_type": "image/png",
  "file_size_bytes": 1240392,
  "width_pixels": 1024,
  "height_pixels": 1024,
  "laplacian_blur_score": 245.8,
  "file_hash_md5": "e4d909c290d0fb1ca068ffaddf22cbd0",
  "analysis_status": "UPLOADED",
  "case_status": "SUBMITTED",
  "message": "Case created and image successfully ingested into DermAI custody.",
  "created_at": "2026-11-03T15:28:00.123456Z"
}
```

> [!IMPORTANT]
> **Zero Fabrication Policy:** The returned `analysis_status` is strictly `UPLOADED`. No model predictions (`predicted_class`, `confidence_score`) are fabricated at upload time.

---

### 3.3 Retrieve Case Details & History (Task 2)
Fetches clinical case details and all attached lesion images. Enforces strict case ownership.

* **Method / Route:** `GET /api/v1/cases/{case_id}`
* **Authentication:** Required
* **Access Rules:**
  * `CLINICIAN`: Can ONLY view cases where `clinician_id == current_user.user_id`. (Returns `403 Forbidden` if another clinician attempts access).
  * `ADMIN` / `AUDITOR` / `PATHOLOGIST`: Full oversight access.

#### Response (`200 OK`):
```json
{
  "case_id": "c731e809-586e-44c1-8418-5ec97d1b3e94",
  "case_number": "CAS-2026-0042",
  "patient_pseudo_id": "PAT_1516",
  "clinician_id": "8b51d1e6-3f59-4d61-b5f7-920f5bca9e02",
  "clinician_username": "dr_smith",
  "current_status": "SUBMITTED",
  "clinical_notes": "Asymmetric pigmented papule on left forearm.",
  "examination_date": "2026-11-03T15:28:00.123456Z",
  "created_at": "2026-11-03T15:28:00.123456Z",
  "images": [
    {
      "image_id": "b17f8a92-9844-48f8-b8ce-e1a5f629c4e2",
      "original_filename": "lesion_photo.png",
      "storage_path": "storage/uploads/b17f8a92-9844-48f8-b8ce-e1a5f629c4e2.png",
      "mime_type": "image/png",
      "file_size_bytes": 1240392,
      "width_pixels": 1024,
      "height_pixels": 1024,
      "laplacian_blur_score": 245.8,
      "analysis_status": "UPLOADED",
      "uploaded_at": "2026-11-03T15:28:00.123456Z"
    }
  ]
}
```

---

### 3.4 List Clinical Cases
Queries cases with pagination and status filtering.

* **Method / Route:** `GET /api/v1/cases?page=1&page_size=20&status=SUBMITTED`
* **Authentication:** Required
* **Scoping:**
  * `CLINICIAN`: Automatically filtered to return ONLY cases owned by the authenticated clinician.
  * `ADMIN` / `AUDITOR`: Returns all cases across the system.

#### Response (`200 OK`):
```json
{
  "total_count": 1,
  "page": 1,
  "page_size": 20,
  "cases": [
    {
      "case_id": "c731e809-586e-44c1-8418-5ec97d1b3e94",
      "case_number": "CAS-2026-0042",
      "patient_pseudo_id": "PAT_1516",
      "clinician_id": "8b51d1e6-3f59-4d61-b5f7-920f5bca9e02",
      "clinician_username": "dr_smith",
      "current_status": "SUBMITTED",
      "clinical_notes": "Asymmetric pigmented papule on left forearm.",
      "examination_date": "2026-11-03T15:28:00.123456Z",
      "created_at": "2026-11-03T15:28:00.123456Z",
      "images": [...]
    }
  ]
}
```

---

### 3.5 Attach Image to Existing Case
Attaches an additional lesion photograph to an existing case.

* **Method / Route:** `POST /api/v1/cases/{case_id}/images/upload`
* **Content-Type:** `multipart/form-data`
* **Authentication:** Required (Case Owner or `ADMIN`)

#### Request Fields:
| Field | Type | Required | Description |
| :--- | :---: | :---: | :--- |
| `file` | `Binary File` | **Yes** | Image file (`.png`, `.jpg`, `.jpeg`) |
| `anatomical_region` | `String` | No | Optional anatomical site update |

#### Response (`201 Created`):
```json
{
  "image_id": "a90f11c2-3344-48f8-b8ce-e1a5f629c4e2",
  "case_id": "c731e809-586e-44c1-8418-5ec97d1b3e94",
  "original_filename": "lesion_dermoscopy.jpg",
  "mime_type": "image/jpeg",
  "file_size_bytes": 948120,
  "width_pixels": 800,
  "height_pixels": 800,
  "laplacian_blur_score": 312.4,
  "file_hash_md5": "f1c2d3e4...",
  "analysis_status": "UPLOADED",
  "message": "Image successfully ingested, verified, and queued for preprocessing and inference.",
  "uploaded_at": "2026-11-03T15:31:00.123456Z"
}
```

---

### 3.6 Health & Readiness Diagnostics
Monitoring probes for infrastructure orchestration (Kubernetes / Docker health checks).

* **Liveness:** `GET /health` (`200 OK` if API and DB respond)
* **Readiness:** `GET /ready` (`200 OK` if DB is accessible AND storage directory is writable)

#### Response (`200 OK`):
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "uptime_seconds": 3412.5,
  "database": "connected",
  "timestamp": "2026-11-03T15:35:00.000000Z"
}
```

---

### 3.7 Automated Clinical Diagnostic Analysis Report Export
Generates and downloads a publication-grade, vector PDF clinical consultation report.

* **Path:** `GET /api/v1/cases/{case_id}/report/pdf`
* **Security:** `Bearer <JWT_TOKEN>` (`CLINICIAN`, `ADMIN`, `PATHOLOGIST`, `AUDITOR`, `PATIENT`)
* **Headers:** `Accept: application/pdf`
* **Response:** Streaming `FileResponse` (`application/pdf`) with `Content-Disposition: attachment; filename="DermAI_Report_{case_number}.pdf"`. Logs `EXPORT_REPORT` in system `audit_logs`.

---

### 3.8 Docker Container Orchestration
The system is fully containerized with multi-stage Docker builds and docker-compose:
```bash
# Build and spin up the complete CDSS cluster (FastAPI + Nginx React Frontend)
docker compose up -d --build

# Inspect running container services
docker compose ps
```

---

## 4. Frontend Integration Examples

### Example: Upload Lesion Photo in JavaScript / React
```javascript
async function uploadLesionCase(file, token, metadata = {}) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("anatomical_region", metadata.region || "FOREARM");
  formData.append("clinical_notes", metadata.notes || "");
  formData.append("diameter_mm", metadata.diameter || "12.0");
  formData.append("elevation", metadata.elevation ? "true" : "false");

  const response = await fetch("http://localhost:8000/api/v1/cases/upload", {
    method: "POST",
    headers: {
      "Authorization": `Bearer ${token}`
    },
    body: formData
  });

  if (!response.ok) {
    const errorData = await response.json();
    throw new Error(errorData.detail || "Upload failed");
  }

  const result = await response.json();
  console.log("Created Case ID:", result.case_id);
  console.log("Ingested Image ID:", result.image_id);
  return result;
}
```

### Example: cURL Image Upload
```bash
# 1. Login to obtain JWT
TOKEN=$(curl -s -X POST http://localhost:8000/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"dr_smith","password":"ClinicianPass123!"}' | jq -r .access_token)

# 2. Upload image to create real retrievable case
curl -X POST http://localhost:8000/api/v1/cases/upload \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@sample_lesion.png;type=image/png" \
  -F "anatomical_region=BACK" \
  -F "clinical_notes=Irregular pigmented lesion"
```

