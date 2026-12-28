// Page « Prévision » : la prochaine heure face au seuil d'alerte réglable.

import * as a from "../analyses.js";
import { COLORS, thresholdLines } from "../charts.js";
import { ddmm, fmt, hhmm } from "../format.js";
import * as ui from "../ui.js";
import { horizonLabel } from "../api.js";
import { drawDay } from "./accueil.js";

const HISTORY_HOURS = 24 * 7;
const CHART_HOURS = 12;
let threshold = null;
let thresholdSource = null;

export function render(state) {
  const { measurements, service, forecasts, byTarget } = state;
  const proposed = a.defaultThreshold(measurements);
  // Le seuil choisi est gardé tant que le jeu de données ne change pas.
  if (threshold === null || thresholdSource !== state.source) {
    threshold = proposed;
    thresholdSource = state.source;
  }
  const attention = a.ATTENTION_RATIO * threshold;
  const now = a.latestReading(measurements);
  const upcoming = forecasts.filter((f) => f.target > now.timestamp);
  const horizon = horizonLabel(service.horizonMinutes);
  const title = horizon ? `Prévision à ${horizon}` : "Prévision";

  let cardsHtml;
  let level = null;
  let latest = null;
  if (!forecasts.length) {
    cardsHtml = ui.cards([
      ui.emptyCard(title, "Prévision indisponible", "alert"),
      ui.emptyCard("Statut", "Nécessite la prévision", "alert"),
      ui.emptyCard("Marge avant le seuil", "Nécessite la prévision"),
      ui.emptyCard("Maximum dans l'heure", "Nécessite la prévision"),
    ]);
  } else {
    latest = forecasts[forecasts.length - 1];
    level = a.alertLevel(latest.value, threshold);
    const margin = threshold - latest.value;
    let top = upcoming[0] ?? latest;
    for (const f of upcoming) if (f.value > top.value) top = f;
    const target = new Date(latest.target);
    cardsHtml = ui.cards([
      ui.card(title, fmt(latest.value), ui.UNIT, `Pour ${hhmm(target)} le ${ddmm(target)}`, "forecast"),
      ui.card("Statut", level, "", `Attention dès ${fmt(attention, 0)} kWh`, ui.levelClass(level)),
      ui.card(margin >= 0 ? "Marge avant le seuil" : "Dépassement prévu", fmt(Math.abs(margin)), "kWh", `Prévision à ${fmt((100 * latest.value) / threshold, 0)} % du seuil`, ui.levelClass(level)),
      ui.card("Maximum dans l'heure", fmt(top.value), ui.UNIT, `Prévu à ${hhmm(new Date(top.target))}`, "forecast"),
    ]);
  }

  const ceiling = Math.max(5 * Math.ceil((Math.max(...measurements.map((m) => m.usage_kwh)) * 1.2) / 5), proposed);
  const counts = a.exceedances(measurements, byTarget, threshold, HISTORY_HOURS);
  let anticipatedText = "Donnée insuffisante : prévision indisponible.";
  let falseText = anticipatedText;
  if (counts.compared) {
    anticipatedText = counts.actual
      ? `${counts.anticipated} sur ${counts.actual} étaient annoncés par la prévision.`
      : "Aucun dépassement réel à anticiper.";
    falseText = `${counts.falseAlarms} alerte(s) prévue(s) sans dépassement réel, sur ${counts.compared} quarts d'heure comparés.`;
  }

  let upcomingRows = [];
  for (const f of upcoming) {
    const lvl = a.alertLevel(f.value, threshold);
    upcomingRows.push([`à ${hhmm(new Date(f.target))}`, `${fmt(f.value)} ${ui.UNIT}`, `<span class="level-${lvl}">${lvl}</span>`]);
  }

  document.getElementById("main").innerHTML =
    ui.banner("Prévision", measurements, service) +
    cardsHtml +
    ui.serviceWarning(state) +
    ui.panel(
      "Prévision face au seuil d'alerte",
      `<div class="controls"><div style="flex:1"><label for="threshold">Seuil d'alerte : <b id="threshold-value">${fmt(threshold, 0)}</b> kWh / 15 min</label>` +
        `<input type="range" id="threshold" min="5" max="${ceiling}" step="1" value="${threshold}"></div></div>` +
        ui.chartBox("chart-day"),
      ui.note("Valeur proposée : 90e centile des mesures réelles (seuls 10 % des quarts d'heure le dépassent).")
    ) +
    `<div class="row">` +
    ui.panel("Heure à venir", upcomingRows.length ? ui.table(["Instant", "Prévu", "Niveau"], upcomingRows, [1]) : ui.note("Prévision indisponible.")) +
    ui.panel("Dépassements sur 7 jours", ui.facts([
      ["📈", "Dépassements réels", `${counts.actual} quarts d'heure au-dessus de ${fmt(threshold, 0)} kWh (soit ${fmt(counts.actual / 4, 1)} h).`],
      ["🎯", "Dépassements anticipés", anticipatedText],
      ["🔕", "Fausses alertes", falseText],
    ])) +
    `</div>`;

  drawDay(a.lastHours(measurements, CHART_HOURS), forecasts, horizon, "chart-day", [
    thresholdLines([
      { value: threshold, color: COLORS.alert, label: `Alerte ${fmt(threshold, 0)}` },
      { value: attention, color: COLORS.warning, label: `Attention ${fmt(attention, 0)}` },
    ]),
  ]);

  document.getElementById("threshold").addEventListener("change", (event) => {
    threshold = Number(event.target.value);
    render(state);
  });
  document.getElementById("threshold").addEventListener("input", (event) => {
    document.getElementById("threshold-value").textContent = fmt(Number(event.target.value), 0);
  });
}
