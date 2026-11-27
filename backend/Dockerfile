# ==============================================================================
# DermAI CDSS Backend Container
# ==============================================================================
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Install system dependencies for OpenCV and raster operations
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY backend/requirements.txt ./backend/
RUN pip install --no-cache-dir -r backend/requirements.txt

# Copy backend application and ML modules
COPY backend/ ./backend/
COPY models/ ./models/
COPY detection/ ./detection/
COPY preprocessing/ ./preprocessing/
COPY artifacts/ ./artifacts/

# Pre-create storage directories
RUN mkdir -p /app/backend/storage/uploads \
             /app/backend/storage/preprocessed \
             /app/backend/storage/heatmaps \
             /app/backend/storage/reports

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
