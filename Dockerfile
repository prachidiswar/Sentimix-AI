# Multi-stage lightweight Dockerfile for Hinglish NLP Toolkit
FROM python:3.12-slim AS base

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy package requirements and files
COPY pyproject.toml setup.py README.md /app/
COPY hinglish_toolkit /app/hinglish_toolkit
COPY api /app/api
COPY frontend /app/frontend
COPY datasets /app/datasets
COPY scripts /app/scripts

# Install dependencies and package
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir fastapi uvicorn pydantic scikit-learn && \
    pip install --no-cache-dir -e .

EXPOSE 8000

ENV PYTHONUNBUFFERED=1
ENV PORT=8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

# Start FastAPI server
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
