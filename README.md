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

Toutes les briques du schéma sont en place : pipeline DVC `ingest → validate →
featurize → split → train → evaluate`, 6 modèles suivis dans MLflow (dont un
ARIMA-Fourier et un LSTM PyTorch), champion dans le Model Registry, CI avec
rapport CML et image Docker, API blue/green derrière Nginx, flows Prefect de
production, de monitoring (KS, χ², PSI, Evidently, Prometheus) et de
réentraînement challenger / champion.

## Résultats

Cible `Usage_kWh_t+1h`. Entraînement janvier – août, validation septembre –
octobre, test (« production ») novembre – décembre, découpage sur l'horodatage
de la cible, sans mélange. Le champion est choisi sur la **RMSE de validation** ;
le test ne sert qu'à mesurer. MAPE calculée sur les intervalles > 5 kWh.

| Modèle | Type | RMSE val. | MAE val. | R² val. | MAPE val. | RMSE test | R² test |
|---|---|---|---|---|---|---|---|
| **XGBoost (champion)** | tabulaire | **13,11** | **6,59** | **0,824** | 32,3 % | **11,99** | **0,852** |
| LSTM (PyTorch) | série temporelle | 13,55 | 6,96 | 0,811 | 36,2 % | 12,83 | 0,830 |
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

## Front web

Tableau de bord sombre de « salle de contrôle » pour le responsable énergie,
en français. C'est un site statique (HTML, CSS, JavaScript et Chart.js, sans
framework ni étape de build) servi par Nginx : il appelle **uniquement l'API**
via le préfixe `/api/` que Nginx relaie vers le proxy blue/green, et ne calcule
aucune prévision lui-même.

```bash
docker compose up -d front        # http://localhost:8080 (l'API et son proxy sont lancés avec)
```

Chaque page suit le même plan : bandeau (période, état du service, horizon lu
dans `/model-info`), 4 chiffres clés, un grand graphique, puis 2 blocs de
détail. Les résultats s'affichent dès l'ouverture, sans bouton.

| Page | Contenu |
|---|---|
| Accueil | consommation actuelle, prévision à t + 1 h, variation, pic 24 h ; courbe 24 h ; 3 constats calculés ; énergie par jour |
| Prévision | **seuil d'alerte réglable** (prévision ≥ seuil → « Alerte », ≥ 80 % → « Attention ») ; heure à venir ; dépassements sur 7 jours |
| Journée | choix du jour, réel / prévu, MAE et RMSE, erreur par heure, 5 plus gros écarts, export CSV |
| Analyse | carte de chaleur heure × jour, semaine / week-end, veille de nuit, types de charge |
| Coût et CO2 | tarifs heures pleines / creuses et facteur CO2 saisis par l'utilisateur ; **estimations** |
| Modèle | scores de validation expliqués, erreur sur les données affichées, variables, état technique |

Les données sont choisies dans le menu latéral : l'exemple de 4 semaines
(`frontend/exemple_tableau_de_bord.csv`) est chargé par défaut, ou un CSV
importé avec les colonnes de l'API (`timestamp`, `usage_kwh`,
`lagging_reactive_power_kvarh`, `leading_reactive_power_kvarh`,
`lagging_power_factor`, `leading_power_factor`) et, en option, `load_type`
(jamais envoyée à l'API). L'API accepte 2 000 mesures par requête : le front
découpe en lots qui se chevauchent de `required_observations - 1` mesures,
sans doublon ni trou. Hors page Modèle, aucun terme technique n'est affiché ;
si l'API est arrêtée, les mesures réelles restent visibles et les prévisions
affichent « — ».

Fichiers : `frontend/index.html`, `style.css`, `js/app.js` (navigation et
chargement des données), `js/api.js` (appels à l'API), `js/csv.js`,
`js/analyses.js` (calculs), `js/charts.js`, `js/ui.js` et `js/pages/*.js`.

## Docker et déploiement blue/green

```bash
docker compose up --build   # API : http://localhost:8000/docs — front : http://localhost:8080
deploy/switch.sh            # déploie le champion courant sur la couleur inactive puis bascule
docker compose down
```

| Service | Contenu | Points clés |
|---|---|---|
| `api-blue`, `api-green` (`Dockerfile`) | API + champion (`models/model.joblib`) | multi-stage `python:3.11-slim`, dépendances réduites (`requirements-api.txt`, `xgboost-cpu`), non-root (uid 10001), `HEALTHCHECK` sur `/health` |
| `nginx` (`deploy/nginx.conf.template`) | reverse-proxy sur le port 8000 | route vers `api-${ACTIVE}` (bleu par défaut), résolution DNS à chaque requête |
| `front` (`frontend/Dockerfile`) | front web statique | `nginx-unprivileged` (non-root), `/api/` relayé vers `nginx:80` |
| `prometheus` (`deploy/prometheus.yml`, `deploy/alerts.yml`) | http://localhost:9090 | scrape des deux API et du Pushgateway, règles d'alerte |
| `pushgateway` | http://localhost:9091 | reçoit les métriques du flow de monitoring |

Le modèle est copié dans l'image : une image = une version du modèle. Il faut
donc avoir `models/model.joblib` (`dvc pull` ou `dvc repro`) avant de construire.
`deploy/switch.sh` lit la couleur active dans Nginx, reconstruit l'image de la
couleur inactive avec le champion courant (`WITH_SERIES=true` automatiquement si
le champion est un LSTM ou un ARIMA), attend que son `/health` réponde, puis
recharge Nginx : aucune coupure. Ports publiés réglables : `API_PORT`,
`FRONT_PORT`, `PROMETHEUS_PORT`, `PUSHGATEWAY_PORT`.

## Supervision et réentraînement (Prefect)

```bash
python -m steelwatt.monitoring.flows production --intensity critical --days 7
python -m steelwatt.monitoring.flows monitoring [--deploy]
python -m steelwatt.monitoring.flows serve [--deploy]    # CRON (params.yaml)
```

Sans serveur Prefect, chaque commande démarre un serveur temporaire. Pour
suivre les runs dans l'interface et laisser tourner les CRON :

```bash
prefect server start                                   # http://127.0.0.1:4200
PREFECT_API_URL=http://127.0.0.1:4200/api python -m steelwatt.monitoring.flows serve
```

| Flow | Rôle |
|---|---|
| `steelwatt-production` | Envoie le jour suivant de novembre – décembre à l'API (`/predict/batch`) et archive mesures et prévisions dans `data/production/`. `DriftSimulator` injecte au choix une dérive `none`, `low`, `moderate` ou `critical` : hausse de la charge, puissance réactive en hausse et facteur de puissance en baisse (vieillissement des condensateurs). |
| `steelwatt-monitoring` | Compare les 7 derniers jours à la période d'entraînement : Kolmogorov-Smirnov et PSI par feature numérique, χ² par feature catégorielle. Une feature dérive si l'écart est significatif (p < 0,05) **et** large (PSI ≥ 0,20). Écrit `reports/drift/drift.json` et le rapport HTML Evidently, publie `drift_share`, PSI et MAE glissante vers le Pushgateway (alerte Prometheus `DriftShareHigh` à 30 %). Si `drift_share ≥ 0,30`, lance le réentraînement. |
| `steelwatt-retraining` | Réentraîne les 6 modèles (LSTM et ARIMA compris) sur train + validation + jours récents, garde les 2 derniers jours pour départager. Le meilleur challenger est comparé au champion servi sur la **MAE** de ces jours ; s'il gagne, il est enregistré dans le registry (alias `@champion`), `models/model.joblib` et `reports/train_metrics.json` sont mis à jour, et `deploy/switch.sh` bascule le trafic (`--deploy`). |

Les seuils, la fenêtre et les CRON sont dans la section `monitoring` de
`params.yaml` ; `API_URL`, `PUSHGATEWAY_URL` et `MLFLOW_TRACKING_URI` se règlent
par variables d'environnement. Sans Pushgateway, les métriques ne sont pas
publiées mais le flow continue.

## Intégration continue

Chaque push et chaque PR lancent `flake8`, `black --check` et `pytest` avec
couverture minimale de 75 %. Sur une PR, un rapport CML commente les métriques
du champion (validation et test, gain sur la persistance), le tableau des 6
modèles et les graphiques. Un dernier job récupère le champion depuis DagsHub
(`dvc pull`, secret `DAGSHUB_TOKEN`), construit l'image de l'API et vérifie
`/health` et `/predict` sur le conteneur.

## Structure du dépôt

```
steelwatt-mlops/
├── .github/workflows/ci.yml   # CI : lint, tests, rapport CML, image Docker
├── data/
│   ├── raw/                   # CSV brut (sortie DVC, non versionné par git)
│   ├── processed/             # features, train / val / prod (sorties DVC)
│   └── production/            # jours simulés par le flow de production
├── deploy/                    # nginx (blue/green), prometheus, alertes, switch.sh
├── models/model.joblib        # champion (sortie DVC)
├── examples/                  # exemples de requêtes /predict et /predict/batch
├── frontend/                  # tableau de bord web statique (index.html, js/, nginx.conf.template, Dockerfile)
├── Dockerfile                 # image de l'API (multi-stage, non-root)
├── docker-compose.yml         # api-blue, api-green, nginx, front, prometheus, pushgateway
├── requirements-api.txt       # dépendances réduites de l'image de l'API
├── notebooks/
│   └── 01_eda_check.ipynb     # vérification Load_Type / fuite de cible
├── reports/
│   ├── validation.json        # contrôles qualité du dataset brut
│   ├── train_metrics.json     # métriques de tous les modèles (val + test)
│   ├── model_comparison.md    # tableau comparatif des 6 modèles
│   ├── metrics.json           # champion sur validation et production
│   ├── drift/                 # drift.json, evidently.html, retrain.json (monitoring)
│   └── figures/               # réel vs prévu, courbe d'apprentissage LSTM
├── src/steelwatt/
│   ├── api/                   # FastAPI : schemas, service, main
│   ├── data/                  # ingest.py, validate.py
│   ├── features/              # build.py (features, cible t+1h), split.py
│   ├── models/                # pipelines, ARIMA, LSTM, train (MLflow), evaluate
│   └── monitoring/            # simulator, production, drift, retrain, flows (Prefect)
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
