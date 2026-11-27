import io
import hashlib
from typing import Tuple
from PIL import Image
import cv2
import numpy as np
from fastapi import HTTPException, status
from app.config import settings

class ImageValidationService:
    PNG_MAGIC_BYTES = b"\x89PNG\r\n\x1a\n"
    JPEG_MAGIC_BYTES_PREFIX = b"\xff\xd8\xff"

    @classmethod
    def compute_md5(cls, file_bytes: bytes) -> str:
        return hashlib.md5(file_bytes).hexdigest()

    @classmethod
    def validate_magic_bytes(cls, file_bytes: bytes, filename: str) -> str:
        """
        Inspect the initial file header bytes to confirm actual image format,
        preventing malicious file extension spoofing (e.g. .exe or .txt renamed to .png).
        """
        if len(file_bytes) < 8:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded file '{filename}' is empty or too small to be a valid image."
            )

        if file_bytes.startswith(cls.PNG_MAGIC_BYTES):
            return "image/png"
        elif file_bytes.startswith(cls.JPEG_MAGIC_BYTES_PREFIX):
            return "image/jpeg"
        else:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=f"Unsupported file format for '{filename}'. Magic byte verification failed. Only true PNG and JPEG files are supported."
            )

    @classmethod
    def validate_file_size(cls, file_bytes: bytes, filename: str):
        size = len(file_bytes)
        if size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded file '{filename}' is empty (0 bytes)."
            )
        if size > settings.MAX_UPLOAD_SIZE_BYTES:
            max_mb = settings.MAX_UPLOAD_SIZE_BYTES / (1024 * 1024)
            actual_mb = size / (1024 * 1024)
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file '{filename}' size ({actual_mb:.2f} MB) exceeds maximum allowed limit ({max_mb:.0f} MB)."
            )

    @classmethod
    def validate_and_inspect_image(cls, file_bytes: bytes, filename: str) -> Tuple[int, int, float, str]:
        """
        Performs deep raster decompression to guarantee the file is not corrupted or truncated.
        Calculates image dimensions (width, height) and Laplacian blur sharpness.
        """
        # 1. Size check
        cls.validate_file_size(file_bytes, filename)

        # 2. Magic byte check
        detected_mime = cls.validate_magic_bytes(file_bytes, filename)

        # 3. PIL Header & Integrity Check
        try:
            with Image.open(io.BytesIO(file_bytes)) as im:
                im.verify()  # Verifies file integrity, throws for truncated files
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Image file '{filename}' is corrupted or truncated. PIL verification failed: {str(e)}"
            )

        # 4. Raster Decode & Dimension Extraction
        try:
            with Image.open(io.BytesIO(file_bytes)) as im:
                width, height = im.size
                rgb_im = im.convert("RGB")
                img_array = np.array(rgb_im)
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to decode image raster data for '{filename}': {str(e)}"
            )

        # 5. Dimension constraints
        if width < settings.MIN_IMAGE_DIMENSION or height < settings.MIN_IMAGE_DIMENSION:
            raise HTTPException(
                status_code=422,
                detail=f"Image dimensions ({width}x{height}) are smaller than required minimum ({settings.MIN_IMAGE_DIMENSION}x{settings.MIN_IMAGE_DIMENSION} px)."
            )

        if width > settings.MAX_IMAGE_DIMENSION or height > settings.MAX_IMAGE_DIMENSION:
            raise HTTPException(
                status_code=422,
                detail=f"Image dimensions ({width}x{height}) exceed maximum allowable size ({settings.MAX_IMAGE_DIMENSION}x{settings.MAX_IMAGE_DIMENSION} px)."
            )

        # 6. Quality Metrics: Laplacian Blur Variance
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        return width, height, round(laplacian_var, 2), detected_mime
