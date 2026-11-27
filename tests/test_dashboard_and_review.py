"""
Tests for Clinician Dashboard, Longitudinal History, Admin Overview, and Pathologist Review endpoints.
"""

import pytest
from fastapi import status


def test_get_cases_stats_summary(client, clinician_auth_headers):
    # Create test cases
    client.post("/api/v1/cases", json={
        "case_number": "CAS-STAT-001",
        "patient_pseudo_id": "PAT_STAT_1"
    }, headers=clinician_auth_headers)

    resp = client.get("/api/v1/cases/stats/summary", headers=clinician_auth_headers)
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()

    assert "total_cases" in data
    assert data["total_cases"] >= 1
    assert "draft_cases" in data
    assert "analyzed_cases" in data
    assert "reviewed_cases" in data
    assert "critical_risk_cases" in data
    assert "high_risk_cases" in data
    assert "recent_cases" in data
    assert isinstance(data["recent_cases"], list)


def test_get_admin_overview(client, clinician_auth_headers):
    resp = client.get("/api/v1/cases/admin/overview", headers=clinician_auth_headers)
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()

    assert "registered_users" in data
    assert len(data["registered_users"]) >= 1
    assert "model_registry" in data
    assert "system_health" in data
    assert data["system_health"]["status"] == "healthy"
    assert "total_cases" in data


def test_case_history_and_clinical_review_flow(client, clinician_auth_headers):
    # 1. Create case
    case_resp = client.post("/api/v1/cases", json={
        "case_number": "CAS-REVIEW-001",
        "patient_pseudo_id": "PAT_REV_1"
    }, headers=clinician_auth_headers)
    assert case_resp.status_code == status.HTTP_201_CREATED
    case_id = case_resp.json()["case_id"]

    # 2. Check initial history
    hist_resp = client.get(f"/api/v1/cases/{case_id}/history", headers=clinician_auth_headers)
    assert hist_resp.status_code == status.HTTP_200_OK
    hist_data = hist_resp.json()
    assert hist_data["case_id"] == case_id
    assert hist_data["current_status"] == "DRAFT"
    assert hist_data["predictions"] == []
    assert hist_data["reviews"] == []

    # 3. Submit clinical review
    review_payload = {
        "agreed_with_ai": True,
        "final_clinical_diagnosis": "BCC",
        "biopsy_ordered": True,
        "biopsy_pathology_result": "Infiltrative Basal Cell Carcinoma confirmed",
        "clinician_comments": "Clinically consistent with histopathology confirmation."
    }
    review_resp = client.post(f"/api/v1/cases/{case_id}/review", json=review_payload, headers=clinician_auth_headers)
    assert review_resp.status_code == status.HTTP_201_CREATED
    rev_data = review_resp.json()
    assert rev_data["case_id"] == case_id
    assert rev_data["final_clinical_diagnosis"] == "BCC"
    assert rev_data["biopsy_ordered"] is True

    # 4. Check case status is updated to REVIEWED
    updated_case = client.get(f"/api/v1/cases/{case_id}", headers=clinician_auth_headers).json()
    assert updated_case["current_status"] == "REVIEWED"

    # 5. Check history contains the review record
    hist_resp2 = client.get(f"/api/v1/cases/{case_id}/history", headers=clinician_auth_headers)
    assert len(hist_resp2.json()["reviews"]) == 1
    assert hist_resp2.json()["reviews"][0]["final_clinical_diagnosis"] == "BCC"

