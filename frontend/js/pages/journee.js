// Page « Journée » : prévu contre réel sur un jour choisi.

import * as a from "../analyses.js";
import { COLORS, barChart, lineChart } from "../charts.js";
import { dayLabel, fmt, hhmm } from "../format.js";
import { toKey } from "../csv.js";
import * as ui from "../ui.js";
import { horizonLabel } from "../api.js";

let chosenDay = null;

export function render(state) {
  const { measurements, service, byTarget } = state;
  const days = a.completeDays(measurements);
  if (!days.length) {
    document.getElementById("main").innerHTML =
      ui.banner("Journée", measurements, service) +
      `<div class="message">Aucune journée complète (96 quarts d'heure) dans ces données.</div>`;
    return;
  }
  const keys = days.map(toKey);
  if (!keys.includes(chosenDay)) chosenDay = keys[keys.length - 1];
  const day = days[keys.indexOf(chosenDay)];

  const comparison = a.dayComparison(measurements, byTarget, day);
  const known = comparison.filter((r) => r.predicted !== null);
  const metrics = a.errorMetrics(known);
  const realKwh = comparison.reduce((s, r) => s + r.actual, 0);

  const cards = [ui.card("Énergie réelle", fmt(realKwh, 0), "kWh", `Mesures réelles du ${dayLabel(day)}`, "actual")];
  if (!metrics) {
    cards.push(ui.emptyCard("Énergie prévue", "Prévision indisponible", "alert"));
    cards.push(ui.emptyCard("Erreur moyenne (MAE)", "Nécessite la prévision"));
    cards.push(ui.emptyCard("Erreur quadratique (RMSE)", "Nécessite la prévision"));
  } else {
    const predictedKwh = known.reduce((s, r) => s + r.predicted, 0);
    const comparedReal = known.reduce((s, r) => s + r.actual, 0);
    let gap = "Réel nul : écart en % non calculé";
    if (comparedReal > 0) gap = `${ui.pct((100 * (predictedKwh - comparedReal)) / comparedReal, 1)} par rapport au réel`;
    if (metrics.n !== comparison.length) gap += ` · ${metrics.n}/96 prévus`;
    cards.push(ui.card("Énergie prévue", fmt(predictedKwh, 0), "kWh", gap, "forecast"));
    cards.push(ui.card("Erreur moyenne (MAE)", fmt(metrics.mae), ui.UNIT, "Écart moyen entre prévu et réel", "forecast"));
    cards.push(ui.card("Erreur quadratique (RMSE)", fmt(metrics.rmse), ui.UNIT, "Pèse davantage les gros écarts", "forecast"));
  }

  let options = "";
  for (let i = 0; i < days.length; i++) {
    options += `<option value="${keys[i]}" ${keys[i] === chosenDay ? "selected" : ""}>${dayLabel(days[i])}</option>`;
  }
  const gapRows = a.largestGaps(comparison).map((r) => [
    `${hhmm(a.intervalStart(r.date))}–${hhmm(r.date)}`,
    `${fmt(r.actual)} kWh`,
    `${fmt(r.predicted)} kWh`,
    `${fmt(r.gap, 2, true)} kWh`,
  ]);

  document.getElementById("main").innerHTML =
    ui.banner("Journée", measurements, service) +
    `<div class="controls" style="margin-bottom:16px"><div><label for="day">Jour analysé</label><select id="day">${options}</select></div>` +
    `<div><button id="export">Exporter en CSV</button></div></div>` +
    ui.cards(cards) +
    ui.serviceWarning(state) +
    (service.online && !state.forecastError && !metrics ? `<div class="message">Pas assez de mesures avant ce jour pour le prévoir.</div>` : "") +
    ui.panel(`Réel et prévu · ${dayLabel(day)}`, ui.chartBox("chart-day")) +
    `<div class="row">` +
    ui.panel("Erreur moyenne par heure", known.length ? ui.chartBox("chart-hours", true) : ui.note("Prévision indisponible.")) +
    ui.panel("Les 5 plus gros écarts", known.length ? ui.table(["Quart d'heure", "Réel", "Prévu", "Écart"], gapRows, [1, 2, 3]) : ui.note("Prévision indisponible."), known.length ? ui.note("Écart positif : la prévision était trop haute.") : "") +
    `</div>`;

  const horizon = horizonLabel(service.horizonMinutes);
  lineChart(
    "chart-day",
    comparison.map((r) => hhmm(r.date)),
    [
      { label: "Réel", data: comparison.map((r) => r.actual), borderColor: COLORS.actual },
      { label: horizon ? `Prévu (à ${horizon})` : "Prévu", data: comparison.map((r) => r.predicted), borderColor: COLORS.forecast, borderDash: [6, 4] },
    ],
    { scales: { y: { title: { display: true, text: ui.UNIT }, beginAtZero: true } }, interaction: { mode: "index", intersect: false } }
  );
  if (known.length) {
    const hours = a.errorsByHour(comparison);
    barChart("chart-hours", hours.map((h) => `${h.hour} h`), [{ label: "MAE (kWh)", data: hours.map((h) => h.mae), backgroundColor: COLORS.forecast }], { plugins: { legend: { display: false } } });
  }

  document.getElementById("day").addEventListener("change", (event) => {
    chosenDay = event.target.value;
    render(state);
  });
  document.getElementById("export").addEventListener("click", () => {
    const blob = new Blob([a.toExport(comparison)], { type: "text/csv;charset=utf-8" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `steelwatt_journee_${chosenDay.slice(0, 10)}.csv`;
    link.click();
    URL.revokeObjectURL(link.href);
  });
}
