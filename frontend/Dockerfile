# syntax=docker/dockerfile:1
# Image du front Streamlit : indépendante du modèle (ni scikit-learn, ni
# XGBoost, ni PyTorch). Elle ne fait qu'appeler l'API désignée par API_URL.
#
#   docker build -t steelwatt-front frontend
#   docker run -p 8501:8501 -e API_URL=http://<adresse-api>:8000 steelwatt-front

# ---- Étape 1 : construction -------------------------------------------------
FROM python:3.11-slim AS builder
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# ---- Étape 2 : exécution ----------------------------------------------------
FROM python:3.11-slim AS runtime
RUN groupadd --system --gid 10001 steelwatt \
 && useradd --system --uid 10001 --gid steelwatt --create-home steelwatt
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    API_URL=http://api:8000 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY *.py *.csv ./
COPY .streamlit ./.streamlit
COPY views ./views
COPY assets ./assets

USER steelwatt
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"]
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
