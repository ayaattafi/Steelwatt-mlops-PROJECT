"""Tests de structure des images Docker et de docker-compose.

Ils ne lancent pas Docker (la CI n'en a pas besoin) : ils vérifient que les
règles de sécurité et de légèreté sont bien écrites dans les fichiers. La
construction réelle est vérifiée avec ``docker build`` / ``docker compose up``.
"""

import json
import re
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILES = {
    "api": ROOT / "Dockerfile",
    "front": ROOT / "frontend" / "Dockerfile",
}


def _instructions(path: Path) -> list[tuple[str, str]]:
    """Lit les instructions d'un Dockerfile (lignes de continuation jointes)."""
    text = re.sub(r"\\\n", " ", path.read_text(encoding="utf-8"))
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            keyword, _, rest = line.partition(" ")
            rows.append((keyword.upper(), rest.strip()))
    return rows


def test_api_image_is_multi_stage_and_slim() -> None:
    """Deux étapes, toutes deux sur python:3.11-slim."""
    stages = [rest for kw, rest in _instructions(DOCKERFILES["api"]) if kw == "FROM"]
    assert len(stages) >= 2
    assert all(stage.startswith("python:3.11-slim") for stage in stages)
    copies = [rest for kw, rest in _instructions(DOCKERFILES["api"]) if kw == "COPY"]
    assert any(c.startswith("--from=builder") for c in copies)


def test_front_image_is_static_nginx() -> None:
    """Le front est un site statique servi par Nginx, sans Python."""
    rows = _instructions(DOCKERFILES["front"])
    stages = [rest for kw, rest in rows if kw == "FROM"]
    assert stages == ["nginxinc/nginx-unprivileged:1.27-alpine"]
    assert not any(kw == "RUN" for kw, _ in rows)
    template = (ROOT / "frontend" / "nginx.conf.template").read_text(encoding="utf-8")
    assert "location /api/" in template and "${API_UPSTREAM}/" in template
    index = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'src="js/app.js"' in index


@pytest.mark.parametrize("name", DOCKERFILES)
def test_image_runs_as_non_root(name: str) -> None:
    """La dernière instruction USER désigne un utilisateur qui n'est pas root."""
    users = [rest for kw, rest in _instructions(DOCKERFILES[name]) if kw == "USER"]
    assert users, "aucune instruction USER"
    assert users[-1] not in ("root", "0")


@pytest.mark.parametrize(("name", "port"), [("api", 8000), ("front", 8080)])
def test_image_has_healthcheck(name: str, port: int) -> None:
    """Un HEALTHCHECK interroge la route de santé du service."""
    checks = [
        rest for kw, rest in _instructions(DOCKERFILES[name]) if kw == "HEALTHCHECK"
    ]
    assert len(checks) == 1
    assert f"127.0.0.1:{port}/" in checks[0]
    expose = [rest for kw, rest in _instructions(DOCKERFILES[name]) if kw == "EXPOSE"]
    assert expose == [str(port)]


def test_api_image_uses_light_requirements() -> None:
    """L'image de l'API n'installe ni l'entraînement, ni PyTorch par défaut."""
    requirements = (ROOT / "requirements-api.txt").read_text(encoding="utf-8")
    packages = {
        line.split("==")[0]
        for line in requirements.splitlines()
        if line and not line.startswith("#")
    }
    assert {"fastapi", "xgboost-cpu", "scikit-learn"} <= packages
    assert not packages & {"torch", "mlflow", "dvc", "matplotlib", "xgboost"}


def test_dockerignore_is_a_whitelist() -> None:
    """Tout est exclu par défaut : ni données, ni .git, ni secrets dans l'image."""
    lines = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    rules = [line for line in lines if line and not line.startswith("#")]
    assert rules[0] == "*"
    allowed = {rule[1:] for rule in rules if rule.startswith("!")}
    assert "models/model.joblib" in allowed
    assert not any(a.startswith(("data", ".dvc", ".git", ".env")) for a in allowed)


def test_compose_runs_blue_green_behind_nginx() -> None:
    """Deux API derrière Nginx, le front parle au proxy, Prometheus scrape le tout."""
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert set(services) == {
        "api-blue",
        "api-green",
        "nginx",
        "front",
        "prometheus",
        "pushgateway",
    }
    assert services["api-blue"]["image"] != services["api-green"]["image"]
    assert services["nginx"]["depends_on"]["api-blue"]["condition"] == "service_healthy"
    assert "environment" not in services["front"]
    assert services["front"]["ports"] == ["${FRONT_PORT:-8080}:8080"]

    template = (ROOT / "deploy" / "nginx.conf.template").read_text(encoding="utf-8")
    assert "api-${ACTIVE}" in template and "resolver 127.0.0.11" in template
    prometheus = yaml.safe_load(
        (ROOT / "deploy" / "prometheus.yml").read_text(encoding="utf-8")
    )
    targets = {
        t
        for job in prometheus["scrape_configs"]
        for s in job["static_configs"]
        for t in s["targets"]
    }
    assert targets == {"api-blue:8000", "api-green:8000", "pushgateway:9091"}
    alerts = yaml.safe_load(
        (ROOT / "deploy" / "alerts.yml").read_text(encoding="utf-8")
    )
    rules = {r["alert"]: r["expr"] for g in alerts["groups"] for r in g["rules"]}
    assert rules["DriftShareHigh"] == "steelwatt_drift_share >= 0.30"
    switch = (ROOT / "deploy" / "switch.sh").read_text(encoding="utf-8")
    assert "nginx -s reload" in switch and "--wait" in switch


def _get(url: str) -> str:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.read().decode("utf-8")
    except (urllib.error.URLError, OSError):
        pytest.skip(f"pile docker compose arrêtée ({url})")


def test_front_serves_app_and_proxies_api() -> None:
    """Pile lancée : le front renvoie la page et relaie /api/health vers l'API."""
    assert "SteelWatt" in _get("http://localhost:8080/")
    health = json.loads(_get("http://localhost:8080/api/health"))
    assert health["status"] == "ok"
