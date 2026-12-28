// Page « Analyse » : habitudes de consommation, sur les mesures réelles seulement.

import * as a from "../analyses.js";
import { COLORS, barChart, lineChart } from "../charts.js";
import { DAY_NAMES, fmt } from "../format.js";
import * as ui from "../ui.js";

export function render(state) {
  const { measurements, service } = state;
  const days = a.completeDays(measurements);
  const split = a.weekSplit(measurements);
  const night = a.nightBase(measurements);

  let weekdayCard = ui.emptyCard("Jour ouvré moyen", "Aucun jour ouvré complet");
  if (split.weekdayKwh !== null) {
    weekdayCard = ui.card("Jour ouvré moyen", fmt(split.weekdayKwh, 0), "kWh / jour", `Moyenne sur ${split.weekdayDays} jours (lun.–ven.)`, "actual");
  }
  let weekendCard = ui.emptyCard("Jour de week-end moyen", "Aucun week-end complet");
  if (split.weekendKwh !== null) {
    let foot = `Moyenne sur ${split.weekendDays} jours`;
    if (split.weekdayKwh) {
      foot = `${ui.pct((100 * (split.weekendKwh - split.weekdayKwh)) / split.weekdayKwh)} par rapport à un jour ouvré`;
    }
    weekendCard = ui.card("Jour de week-end moyen", fmt(split.weekendKwh, 0), "kWh / jour", foot, "actual");
  }
  let nightCard = ui.emptyCard("Veille de nuit", "Niveau moyen de 0 h à 6 h");
  if (night !== null) {
    nightCard = ui.card("Veille de nuit", fmt(night), ui.UNIT, "Niveau moyen de 0 h à 6 h", "actual");
  }

  let html =
    ui.banner("Analyse", measurements, service) +
    ui.cards([
      ui.card("Énergie sur la période", fmt(a.energy(measurements), 0), "kWh", `${days.length} jours complets analysés`, "actual"),
      weekdayCard,
      weekendCard,
      nightCard,
    ]);

  if (!days.length) {
    document.getElementById("main").innerHTML =
      html + `<div class="message">Aucune journée complète (96 quarts d'heure) : analyse impossible.</div>`;
    return;
  }

  const shares = a.loadTypeShares(measurements);
  html +=
    ui.panel("Énergie moyenne par heure et jour de la semaine", heatmapTable(a.weekdayHourHeatmap(measurements)), ui.note("Plus la case est claire, plus l'usine consomme à cette heure-là. Cases vides : jour absent des données.")) +
    `<div class="row">` +
    ui.panel("Semaine et week-end", ui.chartBox("chart-profiles", true)) +
    ui.panel("Types de charge", shares && shares.length ? ui.chartBox("chart-loads", true) : ui.note("Le fichier ne contient pas le type de charge (colonne facultative load_type).")) +
    `</div>`;
  document.getElementById("main").innerHTML = html;

  const profile = a.weekProfiles(measurements);
  lineChart(
    "chart-profiles",
    profile.map((p) => `${p.hour} h`),
    [
      { label: "Jours ouvrés", data: profile.map((p) => p.week), borderColor: COLORS.actual },
      { label: "Week-end", data: profile.map((p) => p.weekend), borderColor: COLORS.forecast },
    ],
    { scales: { y: { title: { display: true, text: ui.UNIT }, beginAtZero: true } } }
  );
  if (shares && shares.length) {
    barChart(
      "chart-loads",
      shares.map((s) => s.label),
      [
        { label: "% de l'énergie", data: shares.map((s) => s.energyShare), backgroundColor: COLORS.actual },
        { label: "% du temps", data: shares.map((s) => s.timeShare), backgroundColor: COLORS.muted },
      ],
      { scales: { y: { max: 100, title: { display: true, text: "%" } } } }
    );
  }
}

// Tableau 7 x 24 coloré : plus la case est claire, plus la valeur est haute.
function heatmapTable(table) {
  let max = 0;
  for (const row of table) for (const v of row) if (v !== null && v > max) max = v;
  let html = '<table class="heatmap"><tr><td></td>';
  for (let h = 0; h < 24; h++) html += `<td>${h}</td>`;
  html += "</tr>";
  for (let d = 0; d < 7; d++) {
    html += `<tr><td>${DAY_NAMES[d]}</td>`;
    for (let h = 0; h < 24; h++) {
      const v = table[d][h];
      if (v === null) {
        html += "<td></td>";
      } else {
        const alpha = max > 0 ? 0.15 + (0.85 * v) / max : 0.15;
        html += `<td class="cell" style="background:rgba(255,122,26,${alpha.toFixed(2)})" title="${fmt(v, 1)} kWh">${Math.round(v)}</td>`;
      }
    }
    html += "</tr>";
  }
  return html + "</table>";
}
