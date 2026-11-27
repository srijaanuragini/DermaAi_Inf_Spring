import time
import json
import base64
import hmac
import hashlib
from datetime import datetime, timedelta, timezone
from typing import Optional, List
import bcrypt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.config import settings
from app.models.database import get_db, User, Role

oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl=f"{settings.API_V1_PREFIX}/auth/login",
    auto_error=False
)

def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("utf-8")

def _b64url_decode(s: str) -> bytes:
    pad = len(s) % 4
    if pad > 0:
        s += "=" * (4 - pad)
    return base64.urlsafe_b64decode(s)

class AuthService:
    @staticmethod
    def hash_password(plain_password: str) -> str:
        """Hash a plaintext password using bcrypt with standard salt."""
        return bcrypt.hashpw(plain_password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")

    @staticmethod
    def verify_password(plain_password: str, hashed_password: str) -> bool:
        """Verify password against bcrypt hash."""
        try:
            return bcrypt.checkpw(plain_password.encode("utf-8"), hashed_password.encode("utf-8"))
        except Exception:
            return False

    @classmethod
    def create_access_token(cls, data: dict, expires_delta: Optional[timedelta] = None) -> str:
        """Generates an RFC 7519 compliant HS256 JSON Web Token."""
        to_encode = data.copy()
        now = datetime.now(timezone.utc)
        if expires_delta:
            expire = now + expires_delta
        else:
            expire = now + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)

        to_encode.update({
            "iat": int(now.timestamp()),
            "exp": int(expire.timestamp())
        })

        header = {"alg": settings.JWT_ALGORITHM, "typ": "JWT"}
        header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
        payload_b64 = _b64url_encode(json.dumps(to_encode, separators=(",", ":")).encode("utf-8"))

        signing_input = f"{header_b64}.{payload_b64}".encode("utf-8")
        key = settings.JWT_SECRET_KEY.encode("utf-8")
        signature = hmac.new(key, signing_input, hashlib.sha256).digest()
        sig_b64 = _b64url_encode(signature)

        return f"{header_b64}.{payload_b64}.{sig_b64}"

    @classmethod
    def decode_access_token(cls, token: str) -> dict:
        """Validates and decodes HS256 JWT, throwing HTTP 401 on signature or expiration failure."""
        parts = token.split(".")
        if len(parts) != 3:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token format. Bearer JWT required.",
                headers={"WWW-Authenticate": "Bearer"}
            )

        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("utf-8")
        key = settings.JWT_SECRET_KEY.encode("utf-8")
        expected_sig = _b64url_encode(hmac.new(key, signing_input, hashlib.sha256).digest())

        if not hmac.compare_digest(sig_b64, expected_sig):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication token signature.",
                headers={"WWW-Authenticate": "Bearer"}
            )

        try:
            payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Could not decode token payload.",
                headers={"WWW-Authenticate": "Bearer"}
            )

        exp = payload.get("exp")
        if exp is None or int(time.time()) > exp:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication token has expired. Please log in again.",
                headers={"WWW-Authenticate": "Bearer"}
            )

        return payload

def get_current_user(
    token: Optional[str] = Depends(oauth2_scheme),
    db: Session = Depends(get_db)
) -> User:
    """
    Dependency for protected routes:
    Extracts Bearer token from HTTP Authorization header, verifies signature & expiry,
    and returns authenticated User entity from database.
    """
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials were not provided. Bearer token required.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    payload = AuthService.decode_access_token(token)
    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token payload missing subject identifier.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated user account no longer exists.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive or disabled."
        )

    return user

def require_roles(*allowed_roles: str):
    """
    Dependency factory enforcing Role-Based Access Control (RBAC).
    Accepts list of allowed role names (e.g. 'ADMIN', 'CLINICIAN').
    """
    def role_checker(current_user: User = Depends(get_current_user)) -> User:
        user_role = current_user.role.role_name if current_user.role else None
        if user_role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access denied. User role '{user_role}' lacks required permissions ({', '.join(allowed_roles)})."
            )
        return current_user
    return role_checker

def seed_default_users(db: Session):
    """Ensures test clinician and admin accounts are provisioned with secure bcrypt hashes."""
    roles = {r.role_name: r.role_id for r in db.query(Role).all()}
    if not roles:
        return

    default_accounts = [
        {
            "username": "admin",
            "email": "admin@dermai.org",
            "full_name": "System Administrator",
            "role_name": "ADMIN",
            "password": "AdminPassword123!",
            "license": "ADMIN-001"
        },
        {
            "username": "dr_smith",
            "email": "smith@dermai.org",
            "full_name": "Dr. Sarah Smith",
            "role_name": "CLINICIAN",
            "password": "ClinicianPass123!",
            "license": "MED-65432"
        },
        {
            "username": "dr_jones",
            "email": "jones@dermai.org",
            "full_name": "Dr. David Jones",
            "role_name": "CLINICIAN",
            "password": "ClinicianPass123!",
            "license": "MED-78901"
        },
        {
            "username": "dr_patel",
            "email": "patel@dermai.org",
            "full_name": "Dr. Priya Patel",
            "role_name": "PATHOLOGIST",
            "password": "PathologistPass123!",
            "license": "PATH-11223"
        },
        {
            "username": "auditor_doe",
            "email": "auditor@dermai.org",
            "full_name": "Jane Doe, Auditor",
            "role_name": "AUDITOR",
            "password": "AuditorPass123!",
            "license": "AUD-99887"
        },
        {
            "username": "patient_john",
            "email": "patient@dermai.org",
            "full_name": "John Doe (Patient)",
            "role_name": "PATIENT",
            "password": "PatientPass123!",
            "license": None
        }
    ]

    for acc in default_accounts:
        user = db.query(User).filter(User.username == acc["username"]).first()
        if not user and acc["role_name"] in roles:
            new_user = User(
                username=acc["username"],
                email=acc["email"],
                full_name=acc["full_name"],
                role_id=roles[acc["role_name"]],
                password_hash=AuthService.hash_password(acc["password"]),
                clinical_license_no=acc["license"],
                is_active=True
            )
            db.add(new_user)
    db.commit()

