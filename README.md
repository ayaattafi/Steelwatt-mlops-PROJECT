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
   Train (Persistance / Ridge / RF / XGBoost / ARIMA-Fourier / LSTM) ──► MLflow ──► Registry (@champion)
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

État actuel (**Jalon 2 + séries temporelles**) : pipeline DVC `ingest → validate →
featurize → split → train → evaluate`, 6 modèles suivis dans MLflow (dont un
ARIMA-Fourier et un LSTM PyTorch), champion dans le Model Registry.

## Résultats

Cible `Usage_kWh_t+1h`. Entraînement janvier – août, validation septembre –
octobre, test (« production ») novembre – décembre, découpage sur l'horodatage
de la cible, sans mélange. Le champion est choisi sur la **RMSE de validation** ;
le test ne sert qu'à mesurer. MAPE calculée sur les intervalles > 5 kWh.

| Modèle | Type | RMSE val. | MAE val. | R² val. | MAPE val. | RMSE test | R² test |
|---|---|---|---|---|---|---|---|
| **XGBoost (champion)** | tabulaire | **13,11** | **6,59** | **0,824** | 32,3 % | **11,99** | **0,852** |
| LSTM (PyTorch) | série temporelle | 13,57 | 6,96 | 0,811 | 36,2 % | 12,85 | 0,830 |
| Random Forest | tabulaire | 13,79 | 6,74 | 0,805 | 37,6 % | 13,77 | 0,804 |
| ARIMA + Fourier | série temporelle | 20,27 | 13,98 | 0,578 | 70,5 % | 19,56 | 0,605 |
| Ridge | tabulaire | 22,41 | 13,95 | 0,484 | 77,5 % | 22,34 | 0,485 |
| Persistance (t+1h = t) | référence | 25,20 | 12,50 | 0,348 | 92,5 % | 24,34 | 0,389 |

Tableau complet : `reports/model_comparison.md`. Sur le test, jamais vu, le
champion gagne 47,6 % de MAE sur la persistance (`reports/metrics.json`,
graphique `reports/figures/pred_vs_actual.png`).

Modèles de séries temporelles :

* **LSTM** : fenêtres glissantes de 96 pas (24 h) → prévision à t + 1 h ;
  normalisation ajustée sur le train seulement ; arrêt anticipé sur les 10 %
  les plus récents du train (la validation reste intacte pour le choix du
  champion) ; courbe `reports/figures/lstm_loss.png`, scalers journalisés
  dans MLflow.
* **ARIMA + Fourier** : ARIMA(2,0,1) sur l'écart aux cycles journalier et
  hebdomadaire, décrits par des termes de Fourier (un SARIMA à saison de 96 pas
  serait très lent et ne gérerait qu'un cycle).

Les deux lisent la fin de la période précédente comme contexte (uniquement du
passé) ; ils sont enregistrés dans MLflow au format `pyfunc`.

`Load_Type` est exclu des features par défaut (`use_load_type` dans
`params.yaml`) : ses 62 jours entièrement « Light » coïncident presque
parfaitement avec les jours de faible consommation (risque de fuite, voir le
notebook).

## API de prévision (FastAPI)

```bash
uvicorn steelwatt.api.main:app --host 0.0.0.0 --port 8000   # docs : http://127.0.0.1:8000/docs
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d @examples/predict_request.json
curl -X POST http://127.0.0.1:8000/predict/batch -H "Content-Type: application/json" \
     -d @examples/predict_batch_request.json
```

| Route | Rôle |
|---|---|
| `POST /predict` | Prévision de la consommation 1 h après la dernière observation reçue |
| `POST /predict/batch` | Une prévision pour chaque instant d'une longue séquence (ex. 192 observations → 96 prévisions, une journée) |
| `GET /health` | 200 si le modèle est chargé, 503 sinon |
| `GET /metrics` | Compteurs Prometheus (prévisions, erreurs, latence, dernière valeur) |
| `GET /model-info` | Modèle servi, version du registry, métriques de validation, nombre d'observations requis |

`/predict` reçoit la **séquence des dernières observations** de 15 min
(horodatage de fin d'intervalle, consommation et 4 mesures électriques), validée
par Pydantic : bornes physiques, pas régulier de 15 min, aucun champ inconnu.
L'API recalcule les features avec **la même fonction** que l'entraînement
(`compute_features`), ce qui évite tout écart entre entraînement et production.
Le minimum d'observations dépend du modèle servi : 97 pour XGBoost (la feature
`lag_96` demande la veille à la même heure, plus l'instant courant), 192 pour un
LSTM de 96 pas. Exemples complets : `examples/predict_request.json` et
`examples/predict_batch_request.json`.

Le modèle chargé est `models/model.joblib` (copie DVC du champion du registry) ;
les chemins se règlent avec `MODEL_PATH`, `TRAIN_REPORT_PATH` et `PARAMS_PATH`.

## Front Streamlit

Tableau de bord sombre de « salle de contrôle » pour le responsable énergie,
en français. Il appelle **uniquement l'API** : il ne charge pas le modèle et
ne calcule aucune prévision lui-même.

```bash
uvicorn steelwatt.api.main:app --port 8000                 # terminal 1 : l'API
cd frontend && API_URL=http://localhost:8000 streamlit run app.py  # terminal 2 (thème appliqué)
```

Chaque page suit le même plan : bandeau (période, état du service, horizon lu
dans `/model-info`), 4 chiffres clés, un grand graphique, puis 2 blocs de
détail. Les résultats s'affichent dès l'ouverture, sans bouton.

| Page | Contenu |
|---|---|
| Accueil | consommation actuelle, prévision à t + 1 h, variation, pic 24 h ; courbe 24 h ; 3 constats calculés ; énergie par jour |
| Prévision | jauge, **seuil d'alerte réglable** (prévision ≥ seuil → « Alerte », ≥ 80 % → « Attention ») ; heure à venir ; dépassements sur 7 jours |
| Journée | choix du jour, réel / prévu, MAE et RMSE, erreur par heure, 5 plus gros écarts, export CSV |
| Analyse | carte de chaleur heure × jour, semaine / week-end, veille de nuit, types de charge |
| Coût et CO2 | tarifs heures pleines / creuses et facteur CO2 saisis par l'utilisateur ; **estimations** |
| Modèle | scores de validation expliqués, erreur sur les données affichées, variables, état technique |

Les données sont choisies une seule fois dans le menu latéral : l'exemple de
4 semaines (`frontend/exemple_tableau_de_bord.csv`) est chargé par défaut, ou
un CSV importé avec les colonnes de l'API (`timestamp`, `usage_kwh`,
`lagging_reactive_power_kvarh`, `leading_reactive_power_kvarh`,
`lagging_power_factor`, `leading_power_factor`) et, en option, `load_type`
(jamais envoyée à l'API). L'API accepte 2 000 mesures par requête : le front
découpe en lots qui se chevauchent de `required_observations - 1` mesures,
sans doublon ni trou. Les réponses sont gardées 60 s (15 s en cas d'échec).
Hors page Modèle, aucun terme technique n'est affiché ; si l'API est arrêtée,
les mesures réelles restent visibles et les prévisions affichent « — ».

## Docker

```bash
docker compose up --build   # API : http://localhost:8000/docs — front : http://localhost:8501
docker compose down
```

| Image | Contenu | Points clés |
|---|---|---|
| `steelwatt-api` (`Dockerfile`) | API + champion (`models/model.joblib`) | multi-stage `python:3.11-slim`, dépendances réduites (`requirements-api.txt`, `xgboost-cpu`), utilisateur non-root (uid 10001), `HEALTHCHECK` sur `/health` |
| `steelwatt-front` (`frontend/Dockerfile`) | front Streamlit | multi-stage, non-root, `HEALTHCHECK` sur `/_stcore/health`, `API_URL=http://api:8000` |

Le front ne démarre qu'une fois l'API déclarée saine (`depends_on: service_healthy`).
Le modèle est copié dans l'image : une image = une version du modèle, ce qui
prépare le déploiement Blue-Green. Il faut donc avoir `models/model.joblib`
(`dvc pull` ou `dvc repro`) avant de construire. Si le champion devient un
modèle de séries temporelles : `docker build --build-arg WITH_SERIES=true -t steelwatt-api .`
(ajoute PyTorch CPU et statsmodels). Ports publiés réglables : `API_PORT`, `FRONT_PORT`.

## Structure du dépôt

```
steelwatt-mlops/
├── .github/workflows/ci.yml   # CI : flake8, black --check, pytest + couverture
├── data/
│   ├── raw/                   # CSV brut (sortie DVC, non versionné par git)
│   └── processed/             # features, train / val / prod (sorties DVC)
├── models/model.joblib        # champion (sortie DVC)
├── examples/                  # exemples de requêtes /predict et /predict/batch
├── frontend/                  # tableau de bord Streamlit (views/, composants, client de l'API, Dockerfile)
├── Dockerfile                 # image de l'API (multi-stage, non-root)
├── docker-compose.yml         # API + front
├── requirements-api.txt       # dépendances réduites de l'image de l'API
├── notebooks/
│   └── 01_eda_check.ipynb     # vérification Load_Type / fuite de cible
├── reports/
│   ├── validation.json        # contrôles qualité du dataset brut
│   ├── train_metrics.json     # métriques de tous les modèles (val + test)
│   ├── model_comparison.md    # tableau comparatif des 6 modèles
│   ├── metrics.json           # champion sur validation et production
│   └── figures/               # réel vs prévu, courbe d'apprentissage LSTM
├── src/steelwatt/
│   ├── api/                   # FastAPI : schemas, service, main
│   ├── data/                  # ingest.py, validate.py
│   ├── features/              # build.py (features, cible t+1h), split.py
│   └── models/                # pipelines, ARIMA, LSTM, train (MLflow), evaluate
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
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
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
