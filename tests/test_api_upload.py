import io
from fastapi import status

def test_upload_valid_png_success(client, clinician_auth_headers, sample_png_bytes):
    # 1. Create a case
    case_resp = client.post("/api/v1/cases", json={
        "case_number": "CAS-IMG-001",
        "patient_pseudo_id": "PAT_IMG_001",
        "anatomical_region": "ARM"
    }, headers=clinician_auth_headers)
    case_id = case_resp.json()["case_id"]

    # 2. Upload image
    files = {
        "file": ("test_lesion.png", sample_png_bytes, "image/png")
    }
    data = {"anatomical_region": "UPPER_ARM"}
    upload_resp = client.post(
        f"/api/v1/cases/{case_id}/images/upload",
        files=files,
        data=data,
        headers=clinician_auth_headers
    )

    assert upload_resp.status_code == status.HTTP_201_CREATED
    upload_data = upload_resp.json()
    assert upload_data["case_id"] == case_id
    assert upload_data["original_filename"] == "test_lesion.png"
    assert upload_data["mime_type"] == "image/png"
    assert upload_data["width_pixels"] == 256
    assert upload_data["height_pixels"] == 256
    assert upload_data["laplacian_blur_score"] >= 0.0
    assert upload_data["analysis_status"] == "UPLOADED"
    assert "file_hash_md5" in upload_data
    # Crucial acceptance criteria: Model predictions must NOT be fabricated!
    assert "predicted_class" not in upload_data

    # 3. Verify case status transitioned to SUBMITTED
    case_detail = client.get(f"/api/v1/cases/{case_id}", headers=clinician_auth_headers).json()
    assert case_detail["current_status"] == "SUBMITTED"
    assert len(case_detail["images"]) == 1
    assert case_detail["images"][0]["analysis_status"] == "UPLOADED"

def test_upload_valid_jpeg_success(client, clinician_auth_headers, sample_jpeg_bytes):
    case_resp = client.post("/api/v1/cases", json={
        "case_number": "CAS-IMG-JPEG",
        "patient_pseudo_id": "PAT_JPEG"
    }, headers=clinician_auth_headers)
    case_id = case_resp.json()["case_id"]

    files = {
        "file": ("lesion.jpg", sample_jpeg_bytes, "image/jpeg")
    }
    upload_resp = client.post(f"/api/v1/cases/{case_id}/images/upload", files=files, headers=clinician_auth_headers)
    assert upload_resp.status_code == status.HTTP_201_CREATED
    assert upload_resp.json()["mime_type"] == "image/jpeg"
    assert upload_resp.json()["width_pixels"] == 300
    assert upload_resp.json()["height_pixels"] == 300

def test_upload_to_nonexistent_case_returns_404(client, clinician_auth_headers, sample_png_bytes):
    fake_case_id = "00000000-0000-0000-0000-000000000000"
    files = {"file": ("lesion.png", sample_png_bytes, "image/png")}
    response = client.post(f"/api/v1/cases/{fake_case_id}/images/upload", files=files, headers=clinician_auth_headers)
    assert response.status_code == status.HTTP_404_NOT_FOUND
    assert "was not found" in response.json()["detail"]

def test_upload_magic_byte_forgery_rejected(client, clinician_auth_headers):
    """Detects text or executable files disguised with a .png extension."""
    case_resp = client.post("/api/v1/cases", json={
        "case_number": "CAS-SPOOF",
        "patient_pseudo_id": "PAT_SPOOF"
    }, headers=clinician_auth_headers)
    case_id = case_resp.json()["case_id"]

    fake_bytes = b"Hello, this is pure plaintext disguised as an image file."
    files = {"file": ("malicious_payload.png", fake_bytes, "image/png")}
    response = client.post(f"/api/v1/cases/{case_id}/images/upload", files=files, headers=clinician_auth_headers)

    assert response.status_code == status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
    assert "Magic byte verification failed" in response.json()["detail"]

def test_upload_corrupted_image_rejected(client, clinician_auth_headers):
    """Detects truncated or corrupt raster images."""
    case_resp = client.post("/api/v1/cases", json={
        "case_number": "CAS-CORRUPT",
        "patient_pseudo_id": "PAT_CORRUPT"
    }, headers=clinician_auth_headers)
    case_id = case_resp.json()["case_id"]

    corrupted_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\xFF" * 50
    files = {"file": ("broken.png", corrupted_bytes, "image/png")}
    response = client.post(f"/api/v1/cases/{case_id}/images/upload", files=files, headers=clinician_auth_headers)

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "corrupted or truncated" in response.json()["detail"]

def test_upload_tiny_image_rejected_422(client, clinician_auth_headers, tiny_image_bytes):
    """Rejects images smaller than minimum diagnostic resolution (100x100)."""
    case_resp = client.post("/api/v1/cases", json={
        "case_number": "CAS-TINY",
        "patient_pseudo_id": "PAT_TINY"
    }, headers=clinician_auth_headers)
    case_id = case_resp.json()["case_id"]

    files = {"file": ("tiny.png", tiny_image_bytes, "image/png")}
    response = client.post(f"/api/v1/cases/{case_id}/images/upload", files=files, headers=clinician_auth_headers)

    assert response.status_code == 422
    assert "smaller than required minimum" in response.json()["detail"]

def test_upload_duplicate_image_conflict(client, clinician_auth_headers, sample_png_bytes):
    """Enforces duplicate rejection based on MD5 checksum."""
    case_resp = client.post("/api/v1/cases", json={
        "case_number": "CAS-DUP-IMG",
        "patient_pseudo_id": "PAT_DUP_IMG"
    }, headers=clinician_auth_headers)
    case_id = case_resp.json()["case_id"]

    files1 = {"file": ("original.png", sample_png_bytes, "image/png")}
    resp1 = client.post(f"/api/v1/cases/{case_id}/images/upload", files=files1, headers=clinician_auth_headers)
    assert resp1.status_code == status.HTTP_201_CREATED

    files2 = {"file": ("second_upload.png", sample_png_bytes, "image/png")}
    resp2 = client.post(f"/api/v1/cases/{case_id}/images/upload", files=files2, headers=clinician_auth_headers)
    assert resp2.status_code == status.HTTP_409_CONFLICT
    assert "Duplicate image rejected" in resp2.json()["detail"]
