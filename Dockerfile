# Hugging Face Spaces (Docker SDK) — serves the web frontend on port 7860.
FROM python:3.10-slim

# System libraries PyBullet needs at import time (software/TinyRenderer).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first for better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App source.
COPY api/ ./api/
COPY templates/ ./templates/
COPY app.py .

# HF Spaces inject secrets (e.g. GEMINI_API_KEY) as environment variables.
ENV PORT=7860
EXPOSE 7860

# Single worker = single shared simulation; threads handle concurrent polling.
CMD ["gunicorn", "-w", "1", "--threads", "8", "-b", "0.0.0.0:7860", \
     "--timeout", "120", "app:app"]
