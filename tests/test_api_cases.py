from fastapi import status

def test_create_case_success(client, clinician_auth_headers):
    payload = {
        "case_number": "CAS-TEST-001",
        "patient_pseudo_id": "PAT_9999",
        "birth_year": 1980,
        "biological_sex": "FEMALE",
        "fitzpatrick_skin_type": 2,
        "anatomical_region": "BACK",
        "diameter_mm": 15.0,
        "elevation": True,
        "itch": True,
        "grew": False,
        "hurt": False,
        "changed": True,
        "bleed": False,
        "clinical_notes": "Suspected pigmented lesion on upper back."
    }
    response = client.post("/api/v1/cases", json=payload, headers=clinician_auth_headers)
    assert response.status_code == status.HTTP_201_CREATED
    data = response.json()
    assert data["case_number"] == "CAS-TEST-001"
    assert data["patient_pseudo_id"] == "PAT_9999"
    assert data["current_status"] == "DRAFT"
    assert data["clinical_notes"] == "Suspected pigmented lesion on upper back."
    assert "case_id" in data
    assert data["images"] == []

def test_create_case_duplicate_number_conflict(client, clinician_auth_headers):
    payload = {
        "case_number": "CAS-TEST-DUP",
        "patient_pseudo_id": "PAT_1001",
        "anatomical_region": "FACE"
    }
    resp1 = client.post("/api/v1/cases", json=payload, headers=clinician_auth_headers)
    assert resp1.status_code == status.HTTP_201_CREATED

    resp2 = client.post("/api/v1/cases", json=payload, headers=clinician_auth_headers)
    assert resp2.status_code == status.HTTP_409_CONFLICT
    assert "already exists" in resp2.json()["detail"]

def test_get_case_by_id_success(client, clinician_auth_headers):
    payload = {
        "case_number": "CAS-TEST-002",
        "patient_pseudo_id": "PAT_1002",
        "anatomical_region": "CHEST"
    }
    create_resp = client.post("/api/v1/cases", json=payload, headers=clinician_auth_headers)
    case_id = create_resp.json()["case_id"]

    # Fetch
    get_resp = client.get(f"/api/v1/cases/{case_id}", headers=clinician_auth_headers)
    assert get_resp.status_code == status.HTTP_200_OK
    data = get_resp.json()
    assert data["case_id"] == case_id
    assert data["case_number"] == "CAS-TEST-002"

def test_get_nonexistent_case_returns_404(client, clinician_auth_headers):
    response = client.get("/api/v1/cases/00000000-0000-0000-0000-000000000000", headers=clinician_auth_headers)
    assert response.status_code == status.HTTP_404_NOT_FOUND
    assert "not found" in response.json()["detail"].lower()

def test_list_cases_pagination(client, clinician_auth_headers):
    client.post("/api/v1/cases", json={
        "case_number": "CAS-PAGE-1",
        "patient_pseudo_id": "PAT_PAGE_1"
    }, headers=clinician_auth_headers)
    response = client.get("/api/v1/cases?page=1&page_size=10", headers=clinician_auth_headers)
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert "total_count" in data
    assert data["page"] == 1
    assert data["page_size"] == 10
    assert len(data["cases"]) >= 1


def test_case_analyze_real_inference_success(client, clinician_auth_headers, sample_png_bytes):
    """Verifies that POST /cases/{case_id}/analyze executes real model inference (Task 5)."""
    # 1. Create a case
    case_resp = client.post("/api/v1/cases", json={
        "case_number": "CAS-ANALYSIS-001",
        "patient_pseudo_id": "PAT_ANALYSIS"
    }, headers=clinician_auth_headers)
    assert case_resp.status_code == status.HTTP_201_CREATED
    case_id = case_resp.json()["case_id"]

    # 2. Upload a valid image to the case
    files = {"file": ("lesion_analysis.png", sample_png_bytes, "image/png")}
    upload_resp = client.post(f"/api/v1/cases/{case_id}/images/upload", files=files, headers=clinician_auth_headers)
    assert upload_resp.status_code == status.HTTP_201_CREATED

    # 3. Trigger Real Model Inference
    analyze_resp = client.post(f"/api/v1/cases/{case_id}/analyze", headers=clinician_auth_headers)
    print("ANALYZE RESP:", analyze_resp.status_code, analyze_resp.json())
    assert analyze_resp.status_code == status.HTTP_200_OK
    data = analyze_resp.json()

    assert data["case_id"] == case_id
    assert data["predicted_class"] in ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
    assert isinstance(data["predicted_class_name"], str)
    assert 0.0 <= data["confidence"] <= 1.0
    assert len(data["all_probabilities"]) == 6
    assert data["analysis_status"] == "ANALYZED"
    assert "prediction_id" in data
    assert data["model_version"] in ["mobilenet_v3_large", "efficientnet_b0", "resnet18"]

    # 4. Verify case record reflects ANALYZED status
    case_detail = client.get(f"/api/v1/cases/{case_id}", headers=clinician_auth_headers).json()
    assert case_detail["current_status"] == "ANALYZED"

