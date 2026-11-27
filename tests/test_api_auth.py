from fastapi import status

def test_login_success(client):
    response = client.post("/api/v1/auth/login", json={
        "username": "dr_smith",
        "password": "ClinicianPass123!"
    })
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert data["username"] == "dr_smith"
    assert data["role"] == "CLINICIAN"
    assert data["full_name"] == "Dr. Sarah Smith"
    assert data["expires_in_seconds"] > 0

def test_login_invalid_password(client):
    response = client.post("/api/v1/auth/login", json={
        "username": "dr_smith",
        "password": "WrongPassword999!"
    })
    assert response.status_code == status.HTTP_401_UNAUTHORIZED
    assert "Incorrect username or password" in response.json()["detail"]

def test_login_nonexistent_user(client):
    response = client.post("/api/v1/auth/login", json={
        "username": "nonexistent_dr",
        "password": "AnyPassword123!"
    })
    assert response.status_code == status.HTTP_401_UNAUTHORIZED
    assert "Incorrect username or password" in response.json()["detail"]

def test_get_me_with_valid_token(client, clinician_auth_headers):
    response = client.get("/api/v1/auth/me", headers=clinician_auth_headers)
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["username"] == "dr_smith"
    assert data["role"] == "CLINICIAN"
    assert data["is_active"] is True
    assert data["clinical_license_no"] == "MED-65432"

def test_get_me_unauthorized_without_token(client):
    response = client.get("/api/v1/auth/me")
    assert response.status_code == status.HTTP_401_UNAUTHORIZED
    assert "Authentication credentials were not provided" in response.json()["detail"]

