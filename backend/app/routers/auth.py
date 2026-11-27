from datetime import timedelta
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.models.database import get_db, User, Role
from app.schemas.api_schemas import LoginRequest, RegisterRequest, TokenResponse, UserProfileResponse
from app.services.auth_service import AuthService, get_current_user
from app.config import settings

router = APIRouter(prefix="/auth", tags=["Authentication & Access Control"])

@router.post(
    "/register",
    response_model=UserProfileResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Clinician / User Registration"
)
def register(user_data: RegisterRequest, db: Session = Depends(get_db)):
    """
    Registers a new clinical or administrative user account with hashed credentials.
    """
    existing_user = db.query(User).filter(
        (User.username == user_data.username) | (User.email == user_data.email)
    ).first()
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A user with this username or email already exists."
        )

    requested_role = (user_data.role or "CLINICIAN").upper()
    role_obj = db.query(Role).filter(Role.role_name == requested_role).first()
    if not role_obj:
        role_obj = db.query(Role).filter(Role.role_name == "CLINICIAN").first()
        if not role_obj:
            role_obj = Role(role_name="CLINICIAN", description="Clinical physician")
            db.add(role_obj)
            db.flush()

    new_user = User(
        username=user_data.username,
        email=user_data.email,
        password_hash=AuthService.hash_password(user_data.password),
        full_name=user_data.full_name,
        role_id=role_obj.role_id,
        clinical_license_no=user_data.clinical_license_no,
        is_active=True
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    return UserProfileResponse(
        user_id=new_user.user_id,
        username=new_user.username,
        email=new_user.email,
        full_name=new_user.full_name,
        role=role_obj.role_name,
        clinical_license_no=new_user.clinical_license_no,
        is_active=new_user.is_active
    )

@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Clinician / User Login"
)
def login(credentials: LoginRequest, db: Session = Depends(get_db)):
    """
    Authenticates clinician or administrator credentials and returns an RFC 7519 HS256 Bearer JWT.
    
    Default provisioned credentials for testing:
    - Clinician 1: `username: dr_smith`, `password: ClinicianPass123!`
    - Clinician 2: `username: dr_jones`, `password: ClinicianPass123!`
    - Administrator: `username: admin`, `password: AdminPassword123!`
    - Pathologist: `username: dr_patel`, `password: PathologistPass123!`
    - Auditor: `username: auditor_doe`, `password: AuditorPass123!`
    """
    user = db.query(User).filter(User.username == credentials.username).first()
    if not user or not AuthService.verify_password(credentials.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is deactivated."
        )

    expires_delta = timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    token = AuthService.create_access_token(
        data={
            "sub": user.user_id,
            "username": user.username,
            "role": user.role.role_name if user.role else "CLINICIAN"
        },
        expires_delta=expires_delta
    )

    return TokenResponse(
        access_token=token,
        token_type="bearer",
        expires_in_seconds=int(expires_delta.total_seconds()),
        user_id=user.user_id,
        username=user.username,
        role=user.role.role_name if user.role else "CLINICIAN",
        full_name=user.full_name
    )

@router.get(
    "/me",
    response_model=UserProfileResponse,
    summary="Get Current User Profile"
)
def get_me(current_user: User = Depends(get_current_user)):
    """
    Returns profile and role authorization metadata for the currently authenticated user.
    """
    return UserProfileResponse(
        user_id=current_user.user_id,
        username=current_user.username,
        email=current_user.email,
        full_name=current_user.full_name,
        role=current_user.role.role_name if current_user.role else "UNKNOWN",
        clinical_license_no=current_user.clinical_license_no,
        is_active=current_user.is_active
    )

