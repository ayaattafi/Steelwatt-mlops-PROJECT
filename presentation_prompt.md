Tu es mon assistant PowerPoint. Mets à jour la présentation ouverte `presentation_steelwatt.pptx` (6 diapositives, « Projet MLOps · Suivi d'avancement », TEKUP University 2026–2027, équipe ATTAFI Aya · CHERNI Louay · KHADHRAOUI Tayf · LAHMER Chedi, enseignant Haythem Ghazouani). Elle date du point d'avancement intermédiaire : le projet est maintenant **terminé** et la présentation devient celle de la **soutenance finale**. Garde la charte graphique, les couleurs, les polices, le pied de page « SteelWatt · Prévision MLOps de la consommation électrique d'une aciérie à 1 h » et la numérotation « n / N ». Garde le français. Ne touche pas aux images existantes sauf indication. Là où j'écris `[CAPTURE : …]`, insère un cadre image vide de la taille indiquée, avec ce texte en gris à l'intérieur : je remplacerai chaque cadre par une capture d'écran du système final.

## Changements globaux

- Sous-titre de la page de titre : remplace « Projet MLOps · Suivi d'avancement » par « Projet MLOps · Soutenance finale ».
- Retire partout les pastilles de légende « Réalisé / En cours / Prévu » : tout est réalisé.
- Remplace la mention « Année universitaire 2026–2027 » seulement si elle est fausse, sinon garde-la.
- La présentation passe de 5 à 8 diapositives numérotées (hors page de titre) : mets à jour « n / 8 ».
- Message central à faire ressortir dès le titre de chaque diapo : le problème est une **série temporelle**, nous avons donc comparé des modèles tabulaires **et** des modèles de séries temporelles (LSTM, ARIMA-Fourier) ; XGBoost reste champion mais le LSTM est à 3 % derrière et reste un challenger automatique du réentraînement.

## Diapo 1 (ex-« 1 / 5 ») — SteelWatt : anticiper les pics électriques d'une aciérie

- Garde Contexte / Problème / Solution.
- Dans le tableau « Équipe », remplace la colonne « Responsabilité prévisionnelle » par « Responsabilité » et supprime la ligne « API, Docker, Prefect, monitoring : répartition à finaliser (modifiable) ». Nouvelle répartition :
  - ATTAFI Aya — Dépôt GitHub, CI GitHub Actions, rapport CML, revue de PR
  - CHERNI Louay — MLflow (tracking, Model Registry @champion), modèles et réentraînement
  - KHADHRAOUI Tayf — DVC + DagsHub, validation des données, pipeline de features
  - LAHMER Chedi — Architecture MLOps, API FastAPI, Docker blue/green, Prefect, monitoring
- Ligne d'objectifs : remplace par « Objectifs : prévision à t + 1 h toutes les 15 min · gain ≥ 20 % vs persistance (atteint : −47 %) · MAE ≤ 5 kWh (non atteint : 6,2 kWh, voir diapo 4) ».

## Diapo 2 — Dataset et formulation ML : une série temporelle à t + 1 h

- Garde tout le contenu (fuite de cible R² = 0,9999, CO2 retiré, découpage janv.–août / sept.–oct. / nov.–déc., source UCI id 851).
- Ajoute un encadré « Pourquoi des modèles de séries temporelles » : « Pas régulier de 15 min, saisonnalité journalière et hebdomadaire, autocorrélation forte : en plus des modèles tabulaires avec lags (1, 4, 96) et moyenne glissante, nous avons entraîné un LSTM (PyTorch, fenêtre de 96 pas = 24 h) et un ARIMA à termes de Fourier (statsmodels). »
- Renomme « Production simulée » en « Production simulée (test, jamais utilisé pour choisir le modèle) ».

## Diapo 3 — Architecture MLOps finale : du dataset au déploiement blue/green

- Remplace l'image actuelle par le fichier `flow.png` à la racine du dépôt (architecture complète réalisée).
- Remplace le texte « Pourquoi ces outils » par une légende en une ligne par bloc :
  - DVC + DagsHub : pipeline ingest → validate → featurize → split → train → evaluate, données et modèle versionnés sur un remote S3 DagsHub.
  - MLflow : chaque entraînement tracé (paramètres, métriques, figures), Model Registry avec alias @champion.
  - GitHub Actions : flake8 + black + pytest (87 tests, couverture 94 %), rapport CML sur chaque PR, construction et test de l'image Docker.
  - Docker Compose : api-blue / api-green derrière Nginx (bascule sans coupure), front web, Prometheus, Pushgateway.
  - Prefect : flow de production (nov.–déc. + simulateur de dérive), flow de monitoring (KS, χ², PSI, Evidently), flow de réentraînement.
  - Boucle : drift_share ≥ 0,30 → réentraînement des 6 modèles → challenger vs champion (MAE) → promotion dans le registry → bascule blue/green.
- Supprime la phrase « Périmètre pour 4 personnes : … ensuite » : tout a été livré.

## Diapo 4 (nouvelle) — Modèles : tabulaires contre séries temporelles

- Titre : « 6 modèles comparés, champion choisi sur la RMSE de validation ».
- Tableau (valeurs exactes du fichier `reports/model_comparison.md`) :

| Modèle | Type | Val RMSE | Val MAE | Val R² | Test RMSE | Test MAE | Test R² | Entraînement |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost (champion) | tabulaire | 13,11 | 6,59 | 0,824 | 11,99 | 6,23 | 0,852 | 1 s |
| LSTM | série temporelle | 13,55 | 6,96 | 0,811 | 12,83 | 6,65 | 0,830 | 251 s |
| Random Forest | tabulaire | 13,79 | 6,74 | 0,805 | 13,77 | 6,82 | 0,804 | 2 s |
| ARIMA-Fourier | série temporelle | 20,27 | 13,98 | 0,578 | 19,56 | 13,59 | 0,605 | 20 s |
| Ridge | tabulaire | 22,41 | 13,95 | 0,484 | 22,34 | 15,76 | 0,485 | 0 s |
| Persistance (naïf) | référence | 25,20 | 12,50 | 0,348 | 24,34 | 11,90 | 0,389 | 0 s |

- Encadré à droite « Lecture » : « XGBoost : −47 % de MAE vs persistance sur la validation et sur le test. Le LSTM est à 3 % du champion et bat tous les autres modèles : il reste challenger automatique à chaque réentraînement. Objectif MAE ≤ 5 kWh non atteint (6,2 kWh en test) : la cible avait été fixée avant la reformulation à t + 1 h ; le gain relatif de 20 % est largement dépassé. »
- Images : à gauche sous le tableau `reports/figures/pred_vs_actual.png` (prévu vs réel) et à droite `reports/figures/lstm_loss.png` (courbe d'apprentissage du LSTM, early stopping). Légendes courtes.
- `[CAPTURE : interface MLflow, vue « Compare runs » des 6 modèles ou Model Registry steelwatt-forecaster avec l'alias @champion — cadre 1/3 de la largeur, en bas à droite]`

## Diapo 5 (nouvelle) — API, front web et déploiement blue/green

- Titre : « Du modèle au service : API FastAPI, front web, bascule sans coupure ».
- Trois colonnes :
  1. API FastAPI : `/predict`, `/predict/batch`, `/health`, `/model-info`, `/metrics` Prometheus ; validation Pydantic (pas de 15 min, bornes physiques) ; le modèle est copié dans l'image : une image = une version du modèle.
  2. Front web : HTML / CSS / JavaScript servi par Nginx, 6 pages (Accueil, Prévision, Journée, Analyse, Coût et CO2, Modèle), import CSV, appels à l'API via le proxy `/api/`.
  3. Déploiement : `docker compose up` lance api-blue, api-green, Nginx (port 8000), front (port 8080), Prometheus (9090), Pushgateway (9091) ; `deploy/switch.sh` construit l'image de la couleur inactive avec le nouveau champion, attend `/health`, puis recharge Nginx : zéro interruption.
- `[CAPTURE : page Swagger http://localhost:8000/docs — cadre 1/3 de la largeur]`
- `[CAPTURE : front web http://localhost:8080, page Accueil avec le graphique réel / prévu — cadre 1/3 de la largeur]`
- `[CAPTURE : terminal « docker compose ps » montrant les 6 conteneurs healthy, ou sortie de deploy/switch.sh « Trafic basculé : api-blue -> api-green » — cadre 1/3 de la largeur]`

## Diapo 6 (nouvelle) — Monitoring de dérive et réentraînement automatique

- Titre : « Boucle fermée : dérive détectée → réentraînement → promotion → bascule ».
- Schéma en 5 étapes (flèches) : Flux de production simulé (1 jour / 15 min, simulateur de dérive none / low / moderate / critical) → Flow de monitoring (fenêtre 7 jours : KS + PSI par feature numérique, χ² par feature catégorielle, rapport HTML Evidently) → Métriques Prometheus via Pushgateway (drift_share, PSI par feature, MAE glissante) et alerte `DriftShareHigh` à 30 % → Réentraînement des 6 modèles sur train + validation + jours récents → Challenger vs champion sur la MAE des 2 derniers jours ; si meilleur : registry @champion, nouvelle image, bascule blue/green.
- Encadré « Démonstration réalisée » : « 7 jours de production avec dérive critique : 7 features sur 13 en dérive (drift_share = 0,54), alerte Prometheus déclenchée, réentraînement lancé, Random Forest promu en version 2 du registry, image api-green construite et trafic basculé automatiquement. »
- `[CAPTURE : interface Prefect http://127.0.0.1:4200, liste des runs steelwatt-production / steelwatt-monitoring / steelwatt-retraining — cadre 1/3]`
- `[CAPTURE : Prometheus http://localhost:9090/alerts avec DriftShareHigh en « firing » — cadre 1/3]`
- `[CAPTURE : rapport Evidently reports/drift/evidently.html (Data Drift) — cadre 1/3]`

## Diapo 7 (ex-« 4 / 5 ») — Travail réalisé et difficultés

- Remplace le tableau « Élément / Statut / Preuve » par la version finale, tout en « ● Réalisé » :
  - Dépôt GitHub : 52 commits conventionnels, PR revues, miroir DagsHub — capture GitHub
  - Pipeline DVC 6 stages, remote DagsHub, `dvc repro` reproductible — dvc.lock
  - Validation des données 7/7 contrôles — reports/validation.json
  - 6 modèles MLflow dont LSTM et ARIMA, Registry @champion — UI MLflow
  - CI GitHub Actions : lint, 87 tests, couverture 94 %, rapport CML, image Docker testée — run vert
  - API FastAPI + Docker non-root + Nginx blue/green — compose
  - Front web (HTML/JS) servi par Nginx — port 8080
  - Prefect : 3 flows, CRON, Evidently, Prometheus, Pushgateway, alertes — UI Prefect
  - Réentraînement automatique et bascule validés de bout en bout — retrain.json
- Mets à jour « Difficultés rencontrées » : garde les 4 premières ; remplace la dernière par ces trois lignes : « Objectif MAE ≤ 5 kWh fixé avant la reformulation : KPI relatif retenu (−47 %) », « Evidently incompatible avec pandas 3 → pandas épinglé en 2.3 », « Scheduler Prefect muet avec SQLAlchemy 2.1 → version épinglée < 2.1 », « Image API sans PyTorch : séparation stricte des imports tabulaire / séquence ».
- Supprime le graphique « Premiers résultats — MAE validation » (remplacé par la diapo 4). Garde les trois petites captures (MLflow, CI, DagsHub) si elles sont encore représentatives, sinon : `[CAPTURE : run CI GitHub Actions vert avec le commentaire CML sur une PR — petit cadre]`.
- `[CAPTURE : dépôt DagsHub (données + modèle DVC) — petit cadre]`

## Diapo 8 (ex-« 5 / 5 ») — Bilan, limites et perspectives

- Remplace la frise S1–S8 par la même frise avec tous les jalons cochés (J2 DVC + MLflow, J3 FastAPI + Docker + CI, J4 Prefect + dérive + Prometheus, Final tag v1.0-release, rapport, soutenance).
- Remplace « Priorités immédiates » par « Bilan » (3 puces) : « Chaîne MLOps complète et reproductible, du CSV brut à la bascule blue/green » · « Modèles de séries temporelles intégrés (LSTM à 3 % du champion) » · « Boucle de dérive validée en conditions réelles ».
- Remplace « Risques et parades » par « Limites et perspectives » :
  - MAE 6,2 kWh > 5 kWh visé — enrichir les features (jours chômés, calendrier de production), tuning du LSTM (attention, horizon multi-pas)
  - Dérive simulée — brancher un vrai flux de compteurs et un Alertmanager (mail / Teams)
  - Un seul site — généraliser à plusieurs ateliers, prévision de la puissance de pointe (kW)
  - Images reconstruites à chaque promotion — registre d'images et déploiement Kubernetes
- Ajoute en bas une ligne « Démo en direct : front http://localhost:8080 · API /docs · MLflow · Prefect · Prometheus ».

## Vérifications finales

- Tous les nombres ci-dessus sont ceux des fichiers du dépôt (`reports/model_comparison.md`, `reports/metrics.json`, `reports/drift/retrain.json`) : ne les arrondis pas davantage et n'en invente aucun.
- Chaque `[CAPTURE : …]` doit rester visible comme un cadre vide avec son texte, pour que je puisse le remplacer.
- Vérifie l'orthographe française, l'alignement des tableaux et que chaque diapo tient sans débordement de texte.
