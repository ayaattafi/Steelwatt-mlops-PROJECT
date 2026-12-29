// Page « Accueil » : la situation de l'usine en un coup d'œil.

import * as a from "../analyses.js";
import { COLORS, barChart, lineChart } from "../charts.js";
import { DAY_NAMES, ddmm, fmt, hhmm, weekday } from "../format.js";
import * as ui from "../ui.js";
import { horizonLabel } from "../api.js";

const WINDOW_HOURS = 24;

export function render(state) {
  const { measurements, service, forecasts, byTarget } = state;
  const now = a.latestReading(measurements);
  const top = a.peak(measurements, WINDOW_HOURS);
  const horizon = horizonLabel(service.horizonMinutes);
  const title = horizon ? `Prévision à ${horizon}` : "Prévision";

  let forecastCard;
  let changeCard;
  if (!forecasts.length) {
    forecastCard = ui.emptyCard(title, "Prévision indisponible", "alert");
    changeCard = ui.emptyCard("Variation prévue", "Nécessite la prévision", "alert");
  } else {
    const latest = forecasts[forecasts.length - 1];
    const target = new Date(latest.target);
    const change = a.variation(now.usage_kwh, latest.value);
    forecastCard = ui.card(title, fmt(latest.value), ui.UNIT, `Pour ${hhmm(target)} le ${ddmm(target)}`, "forecast");
    if (change.pct === null) {
      changeCard = ui.card("Variation prévue", fmt(change.delta, 2, true), "kWh", "% non calculé : consommation actuelle quasi nulle", "forecast");
    } else {
      const trend = change.delta > 0 ? "hausse" : "baisse";
      changeCard = ui.card("Variation prévue", ui.pct(change.pct), "", `${fmt(change.delta, 2, true)} kWh · ${trend}`, "forecast");
    }
  }

  const comparison = a.energyVsPrevious(measurements, WINDOW_HOURS);
  let energyText = `${fmt(comparison.current, 0)} kWh consommés (pas assez d'historique pour comparer).`;
  if (comparison.pct !== null) {
    energyText = `${fmt(comparison.current, 0)} kWh consommés, soit ${ui.pct(comparison.pct)} par rapport aux 24 h précédentes.`;
  }
  const accuracy = a.recentAccuracy(measurements, byTarget, WINDOW_HOURS);
  let accuracyText = "Donnée insuffisante : aucune prévision à comparer au réel.";
  if (accuracy) {
    accuracyText = `Écart moyen de ${fmt(accuracy.mae)} kWh par quart d'heure entre prévu et réel (${accuracy.n} points comparés).`;
  }
  const usual = a.usualPeakHour(measurements);
  let peakText = "Donnée insuffisante : aucun jour de semaine complet.";
  if (usual) {
    peakText = `Vers ${usual.hour} h–${usual.hour + 1} h : ${fmt(usual.meanKwh)} ${ui.UNIT} en moyenne sur ${usual.days} jours de semaine.`;
  }
  const days = a.dailyEnergy(measurements, 7);

  document.getElementById("main").innerHTML =
    ui.banner("Accueil", measurements, service) +
    ui.cards([
      ui.card("Consommation actuelle", fmt(now.usage_kwh), ui.UNIT, `Réel · à ${hhmm(now.date)} le ${ddmm(now.date)}`, "actual"),
      forecastCard,
      changeCard,
      ui.card("Pic sur 24 h", fmt(top.usage_kwh), ui.UNIT, `Réel · à ${hhmm(top.date)} le ${ddmm(top.date)}`, "actual"),
    ]) +
    ui.serviceWarning(state) +
    ui.panel("Dernières 24 heures", ui.chartBox("chart-day")) +
    `<div class="row">` +
    ui.panel("Constats", ui.facts([
      ["⚡", "Énergie des dernières 24 h", energyText],
      ["🎯", "Fiabilité des prévisions (24 h)", accuracyText],
      ["🕘", "Heure de pointe habituelle", peakText],
    ])) +
    ui.panel(
      "Énergie par jour (7 derniers jours)",
      ui.chartBox("chart-days", true),
      days.every((d) => d.complete) ? "" : ui.note("Barres claires : journée incomplète dans les données.")
    ) +
    `</div>`;

  drawDay(a.lastHours(measurements, WINDOW_HOURS), forecasts, horizon);
  barChart(
    "chart-days",
    days.map((d) => `${DAY_NAMES[weekday(d.day)]} ${ddmm(d.day)}`),
    [{ label: "kWh", data: days.map((d) => d.energy), backgroundColor: days.map((d) => (d.complete ? COLORS.actual : COLORS.actual + "66")) }],
    { plugins: { legend: { display: false } } }
  );
}

// Courbe réel + prévu d'une fenêtre, prolongée de l'horizon à venir.
export function drawDay(rows, forecasts, horizon, canvasId = "chart-day", plugins = []) {
  const firstKey = rows[0].timestamp;
  const upcoming = forecasts.filter((f) => f.target > firstKey);
  const labels = new Map();
  for (const m of rows) labels.set(m.timestamp, m.date);
  for (const f of upcoming) if (!labels.has(f.target)) labels.set(f.target, new Date(f.target));
  const keys = [...labels.keys()].sort();
  const actualByKey = new Map(rows.map((m) => [m.timestamp, m.usage_kwh]));
  const forecastByKey = new Map(upcoming.map((f) => [f.target, f.value]));
  lineChart(
    canvasId,
    keys.map((k) => hhmm(labels.get(k))),
    [
      { label: "Réel", data: keys.map((k) => actualByKey.get(k) ?? null), borderColor: COLORS.actual },
      { label: horizon ? `Prévu (à ${horizon})` : "Prévu", data: keys.map((k) => forecastByKey.get(k) ?? null), borderColor: COLORS.forecast, borderDash: [6, 4] },
    ],
    { scales: { y: { title: { display: true, text: ui.UNIT }, beginAtZero: true } }, interaction: { mode: "index", intersect: false } },
    plugins
  );
}
