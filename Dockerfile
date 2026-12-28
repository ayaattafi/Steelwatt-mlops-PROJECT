# syntax=docker/dockerfile:1
# Image de l'API SteelWatt, en deux étapes (multi-stage) :
#   1. « builder » installe les dépendances dans un environnement virtuel ;
#   2. « runtime » ne copie que cet environnement, le code et le modèle.
# Résultat : pas de cache pip ni d'outils de construction dans l'image finale.
#
#   docker build -t steelwatt-api .
#   docker run -p 8000:8000 steelwatt-api
#
# Si le champion devient un modèle de séries temporelles (LSTM, ARIMA) :
#   docker build --build-arg WITH_SERIES=true -t steelwatt-api .

# ---- Étape 1 : construction -------------------------------------------------
FROM python:3.11-slim AS builder

ARG WITH_SERIES=false
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /build
COPY requirements-api.txt ./
RUN pip install -r requirements-api.txt \
 && if [ "$WITH_SERIES" = "true" ]; then \
      pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu \
      && pip install statsmodels==0.15.0 matplotlib==3.11.2; \
    fi

# Le paquet steelwatt lui-même (sans ses dépendances d'entraînement).
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

# ---- Étape 2 : exécution ----------------------------------------------------
FROM python:3.11-slim AS runtime

# libgomp : calcul parallèle (OpenMP) requis par XGBoost.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# Utilisateur sans droits d'administration : si l'API était compromise,
# l'attaquant ne serait pas root dans le conteneur.
RUN groupadd --system --gid 10001 steelwatt \
 && useradd --system --uid 10001 --gid steelwatt --create-home steelwatt

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/models/model.joblib \
    TRAIN_REPORT_PATH=/app/reports/train_metrics.json \
    PARAMS_PATH=/app/params.yaml

COPY --from=builder /opt/venv /opt/venv

# Le champion et sa description, produits par le pipeline DVC. Les fichiers
# appartiennent à root : l'utilisateur de l'API peut les lire, pas les modifier.
WORKDIR /app
COPY params.yaml ./
COPY reports/train_metrics.json ./reports/
COPY models/model.joblib ./models/

USER steelwatt
EXPOSE 8000

# Docker interroge /health : le conteneur passe « unhealthy » si le modèle
# n'est pas chargé (503) ou si l'API ne répond plus.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "steelwatt.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
