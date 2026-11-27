from fastapi import status

def test_upload_valid_image_creates_real_retrievable_case(client, clinician_auth_headers, sample_png_bytes):
    """
    Task 1 Requirement:
    - Accepts multipart image
    - Validates file type, size, and decoding
    - Stores image
    - Creates database record with case_id, owner, storage key, timestamp, status
    - Returns structured response containing actual case ID and upload status
    - No fabricated predictions
    - Verifies case record and image reference persist after request
    """
    files = {
        "file": ("primary_lesion.png", sample_png_bytes, "image/png")
    }
    data = {
        "case_number": "CAS-TASK1-001",
        "patient_pseudo_id": "PAT-TASK1-001",
        "anatomical_region": "UPPER_BACK",
        "diameter_mm": "16.5",
        "elevation": "true",
        "itch": "true",
        "clinical_notes": "Pigmented papule with asymmetrical border."
    }

    # 1. Execute upload-to-case endpoint
    upload_resp = client.post(
        "/api/v1/cases/upload",
        files=files,
        data=data,
        headers=clinician_auth_headers
    )
    assert upload_resp.status_code == status.HTTP_201_CREATED
    result = upload_resp.json()

    # Verify structured response contains real IDs and statuses
    assert "case_id" in result
    assert result["case_number"] == "CAS-TASK1-001"
    assert result["patient_pseudo_id"] == "PAT-TASK1-001"
    assert result["clinician_username"] == "dr_smith"
    assert "image_id" in result
    assert result["mime_type"] == "image/png"
    assert result["width_pixels"] == 256
    assert result["height_pixels"] == 256
    assert result["laplacian_blur_score"] >= 0.0
    assert result["analysis_status"] == "UPLOADED"
    assert result["case_status"] == "SUBMITTED"
    assert "file_hash_md5" in result
    # Explicit acceptance criteria: No fabricated predictions
    assert "predicted_class" not in result
    assert "confidence_score" not in result

    case_id = result["case_id"]

    # 2. Retrieve created case to verify persistence
    get_resp = client.get(f"/api/v1/cases/{case_id}", headers=clinician_auth_headers)
    assert get_resp.status_code == status.HTTP_200_OK
    persisted = get_resp.json()

    assert persisted["case_id"] == case_id
    assert persisted["case_number"] == "CAS-TASK1-001"
    assert persisted["clinician_username"] == "dr_smith"
    assert persisted["current_status"] == "SUBMITTED"
    assert persisted["clinical_notes"] == "Pigmented papule with asymmetrical border."
    assert len(persisted["images"]) == 1
    assert persisted["images"][0]["analysis_status"] == "UPLOADED"
    assert persisted["images"][0]["original_filename"] == "primary_lesion.png"

def test_upload_corrupted_image_rejected(client, clinician_auth_headers):
    """Corrupted / truncated images must be rejected with HTTP 400 Bad Request."""
    corrupted_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\xFE" * 60
    files = {"file": ("corrupted.png", corrupted_bytes, "image/png")}
    response = client.post("/api/v1/cases/upload", files=files, headers=clinician_auth_headers)
    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "corrupted or truncated" in response.json()["detail"]

def test_upload_unsupported_file_rejected(client, clinician_auth_headers):
    """Unsupported files or magic byte spoofing must be rejected with HTTP 415."""
    fake_txt_bytes = b"This is a text file disguised as a png image."
    files = {"file": ("spoof.png", fake_txt_bytes, "image/png")}
    response = client.post("/api/v1/cases/upload", files=files, headers=clinician_auth_headers)
    assert response.status_code == status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
    assert "Magic byte verification failed" in response.json()["detail"]

def test_upload_tiny_image_rejected_422(client, clinician_auth_headers, tiny_image_bytes):
    """Images below diagnostic threshold (100x100) must return controlled 422 error."""
    files = {"file": ("tiny.png", tiny_image_bytes, "image/png")}
    response = client.post("/api/v1/cases/upload", files=files, headers=clinician_auth_headers)
    assert response.status_code == 422
    assert "smaller than required minimum" in response.json()["detail"]

def test_upload_duplicate_image_rejected(client, clinician_auth_headers, sample_png_bytes):
    """Duplicate images must be rejected via MD5 hash comparison (HTTP 409)."""
    files1 = {"file": ("upload1.png", sample_png_bytes, "image/png")}
    r1 = client.post("/api/v1/cases/upload", files=files1, headers=clinician_auth_headers)
    assert r1.status_code == status.HTTP_201_CREATED

    # Attempt to upload exact same image again
    files2 = {"file": ("upload2.png", sample_png_bytes, "image/png")}
    r2 = client.post("/api/v1/cases/upload", files=files2, headers=clinician_auth_headers)
    assert r2.status_code == status.HTTP_409_CONFLICT
    assert "Duplicate image rejected" in r2.json()["detail"]

def test_upload_oversized_file_rejected_413(client, clinician_auth_headers, monkeypatch):
    """Payloads exceeding maximum allowed limit (25 MB) must be rejected with HTTP 413."""
    from app.config import settings
    # Temporarily set max upload to 100 KB to quickly and safely verify 413 response
    monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_BYTES", 100 * 1024)

    large_payload = b"\x89PNG\r\n\x1a\n" + b"\x00" * (120 * 1024)
    files = {"file": ("oversized.png", large_payload, "image/png")}
    response = client.post("/api/v1/cases/upload", files=files, headers=clinician_auth_headers)
    assert response.status_code == 413
    assert "exceeds maximum allowed limit" in response.json()["detail"]

def test_database_failure_cleanup_and_error(client, clinician_auth_headers, sample_png_bytes, monkeypatch):
    """
    Handle storage or database failure without reporting false success:
    When a database error occurs during case creation, the transaction must roll back,
    and HTTP 500 must be returned instead of false success.
    """
    from sqlalchemy.exc import SQLAlchemyError
    from app.models.database import Case

    orig_add = client.db.add

    def mock_add(instance):
        if isinstance(instance, Case):
            raise SQLAlchemyError("Simulated disk I/O lock during case persistence")
        return orig_add(instance)

    monkeypatch.setattr(client.db, "add", mock_add)

    files = {"file": ("rollback_test.png", sample_png_bytes, "image/png")}
    response = client.post("/api/v1/cases/upload", files=files, headers=clinician_auth_headers)
    assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    assert "Database transaction failed" in response.json()["detail"]

