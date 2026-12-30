FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && /opt/venv/bin/pip install -r requirements.txt

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    TOKENIZERS_PARALLELISM=false \
    HF_HOME=/home/appuser/.cache/huggingface

RUN useradd -m -u 1000 appuser \
    && mkdir -p /app /home/appuser/.cache/huggingface /app/data/uploads \
    && chown -R appuser:appuser /app /home/appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appuser config.py db.py retriever.py llm.py rag.py pdf_ingest.py ingest.py ./
COPY --chown=appuser:appuser api ./api
COPY --chown=appuser:appuser frontend ./frontend
COPY --chown=appuser:appuser eval ./eval
COPY --chown=appuser:appuser index/papers.db.gz* index/faiss.index index/manifest.json ./index/
COPY --chown=appuser:appuser index/finance.db index/finance.index index/finance_manifest.json ./index/

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
