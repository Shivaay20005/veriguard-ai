# VeriGuard AI — production image.
#
#   docker build -t veriguard .
#   docker run --rm -p 8000:7860 veriguard
#   open http://127.0.0.1:8000
#
# The image carries only what the server reads at runtime: the FastAPI package,
# the trained artifacts (5 MB) and the four demo samples. The 180 MB of raw
# corpora stay out; they are training input, not application state.

FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=7860

WORKDIR /app

COPY requirements.txt requirements-deploy.txt ./
RUN python -m pip install --no-cache-dir -r requirements-deploy.txt

COPY backend ./backend
COPY src ./src
COPY frontend ./frontend
COPY models ./models
COPY data/samples ./data/samples
COPY data/processed/provenance.json ./data/processed/provenance.json

# The app writes models/reports and data/raw at import time (src/config.py), so
# the runtime user must own the tree.
RUN useradd --create-home --uid 10001 app && chown -R app:app /app
USER app

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','7860')+'/health',timeout=4)"

# One worker on purpose: the short-lived report cache (backend/main.py _results)
# is per-process, so a second worker would 404 every other report download.
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
