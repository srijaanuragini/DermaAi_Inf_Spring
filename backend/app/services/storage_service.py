import os
import uuid
from pathlib import Path
from app.config import settings

class StorageService:
    @classmethod
    def save_raw_image(cls, file_bytes: bytes, original_filename: str, image_id: str) -> tuple[str, str]:
        """
        Saves raw uploaded image bytes to the secure storage directory.
        Returns:
            storage_path (relative path for DB persistence)
            absolute_path (filesystem path)
        """
        extension = Path(original_filename).suffix.lower()
        if extension not in [".png", ".jpg", ".jpeg"]:
            extension = ".png"

        saved_filename = f"{image_id}{extension}"
        dest_dir = settings.UPLOAD_DIR
        dest_dir.mkdir(parents=True, exist_ok=True)

        full_path = dest_dir / saved_filename
        with open(full_path, "wb") as f:
            f.write(file_bytes)

        relative_path = str(Path("storage") / "uploads" / saved_filename).replace("\\", "/")
        return relative_path, str(full_path)

    @classmethod
    def get_preprocessed_dir(cls) -> Path:
        settings.PREPROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        return settings.PREPROCESSED_DIR

    @classmethod
    def get_absolute_path(cls, relative_storage_path: str) -> Path:
        from app.config import BASE_DIR
        return BASE_DIR / relative_storage_path

