"""Tests de structure des images Docker et de docker-compose.

Ils ne lancent pas Docker (la CI n'en a pas besoin) : ils vérifient que les
règles de sécurité et de légèreté sont bien écrites dans les fichiers. La
construction réelle est vérifiée avec ``docker build`` / ``docker compose up``.
"""

from __future__ import annotations

import re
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


@pytest.mark.parametrize("name", DOCKERFILES)
def test_image_is_multi_stage_and_slim(name: str) -> None:
    """Deux étapes, toutes deux sur python:3.11-slim."""
    stages = [rest for kw, rest in _instructions(DOCKERFILES[name]) if kw == "FROM"]
    assert len(stages) >= 2
    assert all(stage.startswith("python:3.11-slim") for stage in stages)
    copies = [rest for kw, rest in _instructions(DOCKERFILES[name]) if kw == "COPY"]
    assert any(c.startswith("--from=builder") for c in copies)


@pytest.mark.parametrize("name", DOCKERFILES)
def test_image_runs_as_non_root(name: str) -> None:
    """La dernière instruction USER désigne un utilisateur qui n'est pas root."""
    users = [rest for kw, rest in _instructions(DOCKERFILES[name]) if kw == "USER"]
    assert users, "aucune instruction USER"
    assert users[-1] not in ("root", "0")


@pytest.mark.parametrize(("name", "port"), [("api", 8000), ("front", 8501)])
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


def test_compose_wires_front_to_healthy_api() -> None:
    """Le front appelle l'API par son nom de service et attend qu'elle soit saine."""
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert set(services) == {"api", "front"}
    front = services["front"]
    assert front["environment"]["API_URL"] == "http://api:8000"
    assert front["depends_on"]["api"]["condition"] == "service_healthy"
