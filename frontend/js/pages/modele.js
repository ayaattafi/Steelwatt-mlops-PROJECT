// Page « Modèle » : qui prévoit, avec quelle fiabilité, et l'état technique.

import * as a from "../analyses.js";
import { scatterChart } from "../charts.js";
import { escapeHtml, fmt } from "../format.js";
import * as ui from "../ui.js";

const SCORE_HELP = {
  mae: ["MAE", "Écart moyen entre prévu et réel, en kWh / 15 min."],
  rmse: ["RMSE", "Comme la MAE, mais pèse davantage les gros écarts."],
  r2: ["R²", "Part des variations de consommation expliquée (1 = parfait)."],
  mape: ["MAPE", "Écart moyen en % (au-dessus de 5 kWh seulement)."],
};

export function render(state) {
  const { measurements, service, byTarget } = state;
  const info = service.info;
  const scores = info ? info.validation_metrics : {};
  const pairs = a.joinForecasts(measurements, byTarget);
  const live = a.errorMetrics(pairs);

  let modelCard = ui.emptyCard("Modèle en service", "Description indisponible", "alert");
  if (info) {
    const metric = (info.selection_metric || "").replace(/^val_/, "").toUpperCase();
    modelCard = ui.card("Modèle en service", info.model_name, info.model_version ? `v${info.model_version}` : "", `Choisi sur la ${metric} de validation (sept.–oct.)`, "forecast");
  }
  const validationFoot = "MAE sur sept.–oct., données jamais vues à l'entraînement";
  let validationCard = ui.emptyCard("Erreur moyenne (validation)", validationFoot, "forecast");
  if ("mae" in scores) validationCard = ui.card("Erreur moyenne (validation)", fmt(scores.mae), ui.UNIT, validationFoot, "forecast");
  const gainFoot = "Erreur réduite par rapport à « dans 1 h = maintenant »";
  let gainCard = ui.emptyCard("Gain sur la persistance", gainFoot, "forecast");
  if (scores.gain_vs_persistence !== undefined) gainCard = ui.card("Gain sur la persistance", fmt(100 * scores.gain_vs_persistence, 0), "%", gainFoot, "forecast");
  let liveCard = ui.emptyCard("Erreur sur vos données", "Nécessite les prévisions");
  if (live) liveCard = ui.card("Erreur sur vos données", fmt(live.mae), ui.UNIT, `MAE sur ${live.n} quarts d'heure affichés`, "forecast");

  const scoreRows = [];
  for (const [key, [label, meaning]] of Object.entries(SCORE_HELP)) {
    if (!(key in scores)) continue;
    let text = fmt(scores[key]);
    if (key === "r2") text = fmt(scores[key], 3);
    if (key === "mape") text = `${fmt(scores[key], 1)} %`;
    scoreRows.push([label, text, meaning]);
  }
  let healthText = `échec (${service.error || "injoignable"})`;
  if (service.health) healthText = `${service.health.status} · modèle chargé : ${service.health.model_loaded ? "oui" : "non"}`;
  const technical = [["Adresse de l'API", `${location.origin}/api`], ["GET /health", escapeHtml(healthText)]];
  if (info) {
    technical.push(["Type de modèle", info.model_type]);
    technical.push(["Horizon", `${info.horizon_minutes} min`]);
    technical.push(["Mesures nécessaires", `${info.required_observations} (passé requis)`]);
    technical.push(["Prévisions", "POST /predict/batch, lots de 2 000 mesures maximum"]);
  }
  const featureRows = info ? info.features.map((name) => [a.describeFeature(name), `<code>${escapeHtml(name)}</code>`]) : [];

  document.getElementById("main").innerHTML =
    ui.banner("Modèle", measurements, service) +
    ui.cards([modelCard, validationCard, gainCard, liveCard]) +
    ui.serviceWarning(state) +
    ui.panel("Réel contre prévu sur les données affichées", pairs.length ? ui.chartBox("chart-scatter") : ui.note("Prévisions indisponibles : impossible de comparer."), pairs.length ? ui.note("Chaque point est un quart d'heure : plus il est proche de la diagonale, meilleure est la prévision.") : "") +
    `<div class="row">` +
    ui.panel("Ce que regarde le modèle", info ? ui.table(["Signification", "Nom technique"], featureRows) : ui.note("Liste indisponible.")) +
    ui.panel("Scores et état technique", (scoreRows.length ? ui.table(["Score (validation)", "Valeur", "Explication"], scoreRows, [1]) : "") + "<br>" + ui.table(["Élément", "Valeur"], technical)) +
    `</div>`;

  if (pairs.length) {
    const max = Math.max(...pairs.map((p) => Math.max(p.actual, p.predicted)));
    scatterChart("chart-scatter", pairs.map((p) => ({ x: p.actual, y: p.predicted })), 5 * Math.ceil(max / 5));
  }
}
