import os
from pathlib import Path
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = BASE_DIR.parent

class Settings(BaseModel):
    PROJECT_NAME: str = "DermAI Clinical Decision Support System"
    VERSION: str = "1.0.0"
    API_V1_PREFIX: str = "/api/v1"
    
    # Database
    DATABASE_URL: str = os.environ.get("DERMAAI_DATABASE_URL", f"sqlite:///{BASE_DIR / 'database.sqlite'}")
    
    # Storage Configuration
    STORAGE_DIR: Path = Path(os.environ.get("DERMAAI_STORAGE_DIR", str(BASE_DIR / "storage")))
    UPLOAD_DIR: Path = STORAGE_DIR / "uploads"
    PREPROCESSED_DIR: Path = STORAGE_DIR / "preprocessed"
    HEATMAP_DIR: Path = STORAGE_DIR / "heatmaps"
    REPORTS_DIR: Path = STORAGE_DIR / "reports"
    
    # File Validation Constraints
    MAX_UPLOAD_SIZE_BYTES: int = 25 * 1024 * 1024  # 25 MB max file size
    ALLOWED_MIME_TYPES: list[str] = ["image/png", "image/jpeg"]
    ALLOWED_EXTENSIONS: list[str] = [".png", ".jpg", ".jpeg"]
    MIN_IMAGE_DIMENSION: int = 100  # pixels
    MAX_IMAGE_DIMENSION: int = 8192  # pixels
    
    # Model Metadata Defaults
    DEFAULT_MODEL_VERSION: str = "v1.0.0-effnetb4"
    DEFAULT_MODEL_ARCHITECTURE: str = "EfficientNet-B4 + GrayWorld"

    # Security & JWT Configuration
    JWT_SECRET_KEY: str = os.environ.get("DERMAAI_JWT_SECRET", "dermai-clinician-auth-secret-key-prod-env-2026")
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24  # 24 hour session

settings = Settings()

# Ensure directories exist
settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
settings.PREPROCESSED_DIR.mkdir(parents=True, exist_ok=True)
settings.HEATMAP_DIR.mkdir(parents=True, exist_ok=True)

