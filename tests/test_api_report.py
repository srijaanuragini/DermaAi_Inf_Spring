"""
Tests for Automated Clinical PDF Report Generation & Export (Task 14).
"""
import pytest
from fastapi import status

def test_download_case_pdf_report(client, clinician_auth_headers):
    # 1. Create a case for report export
    case_resp = client.post("/api/v1/cases", json={
        "case_number": "CAS-REP-001",
        "patient_pseudo_id": "PAT_REP_001",
        "clinical_notes": "Suspected irregular melanocytic lesion on dorsal forearm."
    }, headers=clinician_auth_headers)
    assert case_resp.status_code == status.HTTP_201_CREATED
    case_id = case_resp.json()["case_id"]

    # 2. Download clinical PDF report
    report_resp = client.get(f"/api/v1/cases/{case_id}/report/pdf", headers=clinician_auth_headers)
    assert report_resp.status_code == status.HTTP_200_OK
    assert report_resp.headers.get("content-type") == "application/pdf"
    assert "attachment" in report_resp.headers.get("content-disposition", "")
    assert report_resp.content.startswith(b"%PDF")
    assert len(report_resp.content) > 1000

def test_download_report_unauthorized(client):
    report_resp = client.get("/api/v1/cases/fake-id/report/pdf")
    assert report_resp.status_code == status.HTTP_401_UNAUTHORIZED
