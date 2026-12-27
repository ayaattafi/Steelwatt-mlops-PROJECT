# SteelWatt — Prévision MLOps de la consommation d'une aciérie

[![CI](https://github.com/ayaattafi/Steelwatt-mlops-PROJECT/actions/workflows/ci.yml/badge.svg)](https://github.com/ayaattafi/Steelwatt-mlops-PROJECT/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![DVC](https://img.shields.io/badge/data-DVC%20%2B%20DagsHub-945dd6)

## Problème métier

La sidérurgie est l'un des secteurs les plus énergivores. La facture d'électricité de
l'aciérie DAEWOO Steel (Gwangyang, Corée du Sud) dépend de l'énergie consommée, des
pics de puissance appelée et de la qualité de l'énergie (puissance réactive, facteur
de puissance).

**SteelWatt prévoit toutes les 15 minutes la consommation de l'heure à venir**
(`Usage_kWh` à *t + 1 h*) à partir de l'historique récent. Si la prévision dépasse un
seuil de pointe, une alerte permet de décaler les opérations non critiques vers les
heures creuses. Objectif : MAE ≤ 5 kWh par intervalle et gain ≥ 20 % par rapport à la
persistance naïve.

On prévoit *t + 1 h* et non l'instant courant, car `Usage_kWh` se déduit presque
exactement de la puissance réactive et du facteur de puissance du même intervalle
(fuite de cible, voir [notebooks/01_eda_check.ipynb](notebooks/01_eda_check.ipynb)).

La fiche de cadrage complète est dans [SYNOPSIS.md](SYNOPSIS.md).

## Architecture

```
UCI Steel Industry ──► DVC + DagsHub (ingest → validate → featurize [lags, t+1h] → split temporel)
                                         │
                                         ▼
   Train (Persistance / Ridge / RF / XGBoost) ──► MLflow Tracking ──► Registry (@champion)
                                         │
                                         ▼
GitHub (PR) ──► Actions CI (lint + pytest) + rapport CML ──► Image Docker ──► Nginx ──► API blue / green
                                         │
                                         ▼
  Flux de production simulé (nov.-déc. + DriftSimulator) ──► Flow Prefect monitoring (KS, χ², PSI)
                                         │                          │
                                         │                          ├──► /metrics ──► Prometheus (alerte)
                                         │                          └──► Rapport HTML Evidently
                                         ▼
               drift_share ≥ 0.30 ──► Flow Prefect de réentraînement (données récentes incluses)
                                         │
               challenger meilleur que le champion (MAE) ? ──► promotion Registry ──► bascule Blue/Green
```

État actuel (**Jalon 2**) : pipeline DVC `ingest → validate → featurize → split →
train → evaluate`, 4 modèles suivis dans MLflow, champion dans le Model Registry.

## Résultats (Jalon 2)

Cible `Usage_kWh_t+1h`. Entraînement janvier – août, validation septembre –
octobre, production novembre – décembre (découpage sur l'horodatage de la cible).

| Modèle | MAE val. | RMSE val. | R² val. |
|---|---|---|---|
| Persistance (référence) | 12,50 | 25,20 | 0,348 |
| Ridge | 13,95 | 22,41 | 0,484 |
| Random Forest | 6,74 | 13,79 | 0,805 |
| **XGBoost (champion)** | **6,59** | **13,11** | **0,824** |

Sur la période de production, jamais vue, le champion obtient MAE 6,23 kWh,
RMSE 11,99 et R² 0,852, soit un gain de 47,6 % sur la persistance
(`reports/metrics.json`, graphique `reports/figures/pred_vs_actual.png`).

`Load_Type` est exclu des features par défaut (`use_load_type` dans
`params.yaml`) : ses 62 jours entièrement « Light » coïncident presque
parfaitement avec les jours de faible consommation (risque de fuite, voir le
notebook).

## Structure du dépôt

```
steelwatt-mlops/
├── .github/workflows/ci.yml   # CI : flake8, black --check, pytest + couverture
├── data/
│   ├── raw/                   # CSV brut (sortie DVC, non versionné par git)
│   └── processed/             # features, train / val / prod (sorties DVC)
├── models/model.joblib        # champion (sortie DVC)
├── notebooks/
│   └── 01_eda_check.ipynb     # vérification Load_Type / fuite de cible
├── reports/
│   ├── validation.json        # contrôles qualité du dataset brut
│   ├── train_metrics.json     # comparaison des modèles (validation)
│   ├── metrics.json           # champion sur validation et production
│   └── figures/               # graphique réel vs prévu
├── src/steelwatt/
│   ├── data/                  # ingest.py, validate.py
│   ├── features/              # build.py (features, cible t+1h), split.py
│   └── models/                # pipelines, persistance, train (MLflow), evaluate
├── tests/                     # tests pytest (sans réseau)
├── params.yaml                # paramètres du pipeline (features, split, modèles)
├── dvc.yaml / dvc.lock        # pipeline DVC
├── pyproject.toml             # packaging + black / pytest / coverage
├── requirements.txt           # dépendances épinglées
├── requirements-dev.txt       # outils de dev (tests, lint, notebook)
└── SYNOPSIS.md                # fiche de cadrage
```

## Installation et reproduction

Prérequis : Python 3.11.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt && pip install -e . --no-deps
```

Reproduction en 3 commandes :

```bash
git clone https://github.com/ayaattafi/Steelwatt-mlops-PROJECT.git && cd Steelwatt-mlops-PROJECT
dvc pull        # récupère données et modèle depuis le remote DagsHub
pytest --cov    # tests + couverture
```

`dvc pull` demande un token DagsHub personnel, stocké hors de git :

```bash
dvc remote modify origin --local access_key_id <TOKEN>
dvc remote modify origin --local secret_access_key <TOKEN>
```

Sans accès au remote, `dvc repro` retélécharge le dataset depuis UCI et rejoue
tout le pipeline. Pour consulter les expériences MLflow :

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000
```

La variable `MLFLOW_TRACKING_URI` permet d'utiliser un serveur MLflow à la place
de la base locale.

## Équipe

- ATTAFI Aya
- CHERNI Louay
- KHADHRAOUI Tayf
- LAHMER Chedi

## Dataset et citation

*Steel Industry Energy Consumption*, UCI Machine Learning Repository (id 851), 2021.
DOI : [10.24432/C52G8C](https://doi.org/10.24432/C52G8C) — licence
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

```bibtex
@misc{steel_industry_energy_consumption_851,
  author       = {E, Sathishkumar V and Cho, Yongyun},
  title        = {{Steel Industry Energy Consumption}},
  year         = {2021},
  howpublished = {UCI Machine Learning Repository},
  note         = {DOI: https://doi.org/10.24432/C52G8C}
}
```
