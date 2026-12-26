# =============================================================================
# MAINTiDOC Enterprise — Dockerfile Unifié (FastAPI + Streamlit + Bot Telegram)
# =============================================================================
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

COPY . .

EXPOSE 8000 8501

CMD ["streamlit", "run", "Partie 1/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
