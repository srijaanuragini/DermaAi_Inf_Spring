from fastapi import status

def test_request_protected_endpoint_without_valid_credentials(client):
    """
    Task 2 Requirement:
    Protected endpoints return 401 Unauthorized when requested without valid credentials.
    """
    # 1. Without any credentials
    resp1 = client.get("/api/v1/cases/00000000-0000-0000-0000-000000000000")
    assert resp1.status_code == status.HTTP_401_UNAUTHORIZED
    assert "Authentication credentials were not provided" in resp1.json()["detail"]

    # 2. With invalid / tampered token
    resp2 = client.get(
        "/api/v1/cases/00000000-0000-0000-0000-000000000000",
        headers={"Authorization": "Bearer invalid.fake.token"}
    )
    assert resp2.status_code == status.HTTP_401_UNAUTHORIZED

def test_request_case_as_authorized_owner(client, clinician_auth_headers, sample_png_bytes):
    """
    Task 2 Requirement:
    Authorized case owner (dr_smith) successfully retrieves their own case.
    """
    # Create case as dr_smith
    files = {"file": ("smith_case.png", sample_png_bytes, "image/png")}
    data = {"case_number": "CAS-SMITH-001"}
    upload_resp = client.post(
        "/api/v1/cases/upload",
        files=files,
        data=data,
        headers=clinician_auth_headers
    )
    case_id = upload_resp.json()["case_id"]

    # Retrieve case as dr_smith
    get_resp = client.get(f"/api/v1/cases/{case_id}", headers=clinician_auth_headers)
    assert get_resp.status_code == status.HTTP_200_OK
    assert get_resp.json()["case_id"] == case_id
    assert get_resp.json()["clinician_username"] == "dr_smith"

def test_attempt_access_another_clinicians_case_fails_403(
    client,
    clinician_auth_headers,
    other_clinician_auth_headers,
    sample_png_bytes
):
    """
    Task 2 Core Validation:
    Demonstrate that the backend enforces case ownership:
    Clinician B (dr_jones) attempts to access Clinician A's (dr_smith) case using its ID,
    and the backend blocks the request with HTTP 403 Forbidden.
    """
    # 1. dr_smith creates a case
    files = {"file": ("smith_private.png", sample_png_bytes, "image/png")}
    data = {"case_number": "CAS-SMITH-PRIVATE"}
    create_resp = client.post(
        "/api/v1/cases/upload",
        files=files,
        data=data,
        headers=clinician_auth_headers
    )
    case_id = create_resp.json()["case_id"]

    # 2. dr_jones attempts to access dr_smith's case
    cross_access_resp = client.get(
        f"/api/v1/cases/{case_id}",
        headers=other_clinician_auth_headers
    )
    assert cross_access_resp.status_code == status.HTTP_403_FORBIDDEN
    detail = cross_access_resp.json()["detail"]
    assert "Access denied" in detail
    assert "cases belonging to other practitioners" in detail

def test_privileged_roles_can_access_cases(
    client,
    clinician_auth_headers,
    admin_auth_headers,
    auditor_auth_headers,
    sample_png_bytes
):
    """
    Task 2 Role Design:
    Admin and Auditor roles possess authorized system oversight to view cases.
    """
    # dr_smith creates case
    files = {"file": ("clinic_case.png", sample_png_bytes, "image/png")}
    data = {"case_number": "CAS-AUDITABLE-001"}
    create_resp = client.post(
        "/api/v1/cases/upload",
        files=files,
        data=data,
        headers=clinician_auth_headers
    )
    case_id = create_resp.json()["case_id"]

    # Admin accesses case
    admin_resp = client.get(f"/api/v1/cases/{case_id}", headers=admin_auth_headers)
    assert admin_resp.status_code == status.HTTP_200_OK

    # Auditor accesses case
    auditor_resp = client.get(f"/api/v1/cases/{case_id}", headers=auditor_auth_headers)
    assert auditor_resp.status_code == status.HTTP_200_OK

def test_nonexistent_case_returns_404(client, clinician_auth_headers):
    """Querying a nonexistent case ID returns HTTP 404 Not Found."""
    fake_id = "00000000-0000-0000-0000-000000000000"
    response = client.get(f"/api/v1/cases/{fake_id}", headers=clinician_auth_headers)
    assert response.status_code == status.HTTP_404_NOT_FOUND
    assert "was not found" in response.json()["detail"]

def test_clinician_cannot_upload_to_another_clinicians_case(
    client,
    clinician_auth_headers,
    other_clinician_auth_headers,
    sample_jpeg_bytes
):
    """Clinician B cannot attach images to Clinician A's case."""
    # dr_smith creates case
    files1 = {"file": ("smith_orig.jpg", sample_jpeg_bytes, "image/jpeg")}
    data1 = {"case_number": "CAS-SMITH-ATTACH"}
    create_resp = client.post(
        "/api/v1/cases/upload",
        files=files1,
        data=data1,
        headers=clinician_auth_headers
    )
    case_id = create_resp.json()["case_id"]

    # dr_jones attempts to attach an image to dr_smith's case
    files2 = {"file": ("jones_attempt.jpg", sample_jpeg_bytes, "image/jpeg")}
    attack_resp = client.post(
        f"/api/v1/cases/{case_id}/images/upload",
        files=files2,
        headers=other_clinician_auth_headers
    )
    assert attack_resp.status_code == status.HTTP_403_FORBIDDEN
    assert "Access denied" in attack_resp.json()["detail"]

def test_case_listing_ownership_scoping(
    client,
    clinician_auth_headers,
    other_clinician_auth_headers,
    admin_auth_headers,
    sample_png_bytes,
    sample_jpeg_bytes
):
    """
    Task 2 Scoping:
    dr_smith only sees dr_smith's cases in list.
    dr_jones only sees dr_jones's cases in list.
    admin sees all cases.
    """
    # 1. dr_smith creates case 1
    client.post(
        "/api/v1/cases/upload",
        files={"file": ("smith_c1.png", sample_png_bytes, "image/png")},
        data={"case_number": "CAS-SCOPE-SMITH-1"},
        headers=clinician_auth_headers
    )

    # 2. dr_jones creates case 2
    client.post(
        "/api/v1/cases/upload",
        files={"file": ("jones_c2.jpg", sample_jpeg_bytes, "image/jpeg")},
        data={"case_number": "CAS-SCOPE-JONES-2"},
        headers=other_clinician_auth_headers
    )

    # 3. dr_smith lists cases -> should only contain dr_smith's cases
    smith_list = client.get("/api/v1/cases", headers=clinician_auth_headers).json()["cases"]
    smith_numbers = [c["case_number"] for c in smith_list]
    assert "CAS-SCOPE-SMITH-1" in smith_numbers
    assert "CAS-SCOPE-JONES-2" not in smith_numbers

    # 4. dr_jones lists cases -> should only contain dr_jones's cases
    jones_list = client.get("/api/v1/cases", headers=other_clinician_auth_headers).json()["cases"]
    jones_numbers = [c["case_number"] for c in jones_list]
    assert "CAS-SCOPE-JONES-2" in jones_numbers
    assert "CAS-SCOPE-SMITH-1" not in jones_numbers

    # 5. admin lists cases -> contains both
    admin_list = client.get("/api/v1/cases", headers=admin_auth_headers).json()["cases"]
    admin_numbers = [c["case_number"] for c in admin_list]
    assert "CAS-SCOPE-SMITH-1" in admin_numbers
    assert "CAS-SCOPE-JONES-2" in admin_numbers

