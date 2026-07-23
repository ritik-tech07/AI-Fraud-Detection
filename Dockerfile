# ============================================================
# AI Fraud Detection System — Production Dockerfile
# Multi-stage build: keeps final image lean by not shipping
# build tools needed only during dependency installation.
# ============================================================

# ---------- Stage 1: Builder ----------
FROM python:3.11-slim AS builder

WORKDIR /build

# System dependencies needed to compile some Python packages
# (e.g. xgboost, lightgbm, shap have native extensions)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# ---------- Stage 2: Runtime ----------
FROM python:3.11-slim

WORKDIR /app

# libgomp1 is required at RUNTIME too (XGBoost/LightGBM use OpenMP)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from the builder stage
COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH

# Copy application code
COPY . .

# Ensure required runtime directories exist even if empty locally
RUN mkdir -p logs database data/uploads

# Environment defaults (overridden by .env / docker-compose / -e flags)
ENV FLASK_ENV=production
ENV FLASK_DEBUG=False
ENV FLASK_PORT=5000
ENV PYTHONUNBUFFERED=1

EXPOSE 5000

# Basic container-level health check hitting our /api/health endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/api/health')" || exit 1

# Run with Gunicorn — 4 worker processes, bind to all interfaces
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-5000} --workers 4 --timeout 120 app:app"]