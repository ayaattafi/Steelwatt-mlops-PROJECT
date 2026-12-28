// Page « Coût et CO2 » : estimations à partir des tarifs et du facteur saisis.

import * as a from "../analyses.js";
import { COLORS, barChart } from "../charts.js";
import { DAY_NAMES, ddmm, fmt, weekday } from "../format.js";
import * as ui from "../ui.js";

// Valeurs d'exemple, à remplacer par celles du contrat.
const settings = { currency: "€", peakPrice: 0.2, offpeakPrice: 0.12, peakStart: 8, peakEnd: 20, co2Factor: 0.45 };

export function render(state) {
  const { measurements, service } = state;
  const tariff = settings;
  const detail = a.costs(measurements, tariff);
  const days = a.dailyCosts(measurements, tariff);
  const weekdayDays = days.filter((d) => d.complete && weekday(d.day) < 5);
  const totalCost = detail.reduce((s, c) => s + c.cost, 0);
  const totalKwh = a.energy(measurements);
  const tonnes = a.emissionsTonnes(totalKwh, settings.co2Factor);
  const cur = settings.currency;

  let weekdayCard = ui.emptyCard("Jour ouvré moyen", "Aucun jour ouvré complet");
  if (weekdayDays.length) {
    const meanCost = weekdayDays.reduce((s, d) => s + d.total, 0) / weekdayDays.length;
    weekdayCard = ui.card("Jour ouvré moyen", fmt(meanCost, 0), `${cur} / jour`, `Moyenne sur ${weekdayDays.length} jours · estimation`, "actual");
  }
  let peakCard = ui.emptyCard("Part en heures pleines", "Aucune consommation");
  if (totalCost && totalKwh) {
    const peakRows = detail.filter((c) => c.peak);
    const costShare = (100 * peakRows.reduce((s, c) => s + c.cost, 0)) / totalCost;
    const energyShare = (100 * peakRows.reduce((s, c) => s + c.kwh, 0)) / totalKwh;
    peakCard = ui.card("Part en heures pleines", fmt(costShare, 0), "% du coût", `${fmt(energyShare, 0)} % de l'énergie (${settings.peakStart} h–${settings.peakEnd} h)`, "actual");
  }

  const top = a.costliestHours(measurements, tariff);
  const topRows = top.map((r) => [`${r.hour} h – ${(r.hour + 1) % 24} h`, `${fmt(r.kwh, 0)} kWh`, `${fmt(r.cost, 2)} ${cur}`, r.peak ? "pleine" : "creuse"]);
  const split = a.weekSplit(measurements);
  const co2Facts = [["🏭", "Sur la période", `${fmt(tonnes, 1)} t CO2e pour ${fmt(totalKwh, 0)} kWh consommés.`]];
  if (split.weekdayKwh !== null) co2Facts.push(["📅", "Jour ouvré moyen", `${fmt(split.weekdayKwh * settings.co2Factor, 0)} kg CO2e par jour.`]);
  if (split.weekendKwh !== null) co2Facts.push(["🌙", "Jour de week-end moyen", `${fmt(split.weekendKwh * settings.co2Factor, 0)} kg CO2e par jour.`]);
  co2Facts.push(["ℹ️", "Méthode", "Énergie mesurée x facteur d'émission saisi. Estimation : le facteur réel dépend du fournisseur et de l'heure."]);

  document.getElementById("main").innerHTML =
    ui.banner("Coût et CO2", measurements, service) +
    ui.panel(
      "Hypothèses de calcul",
      `<form id="tariff" class="controls">` +
        field("currency", "Monnaie", `<select name="currency"><option>€</option><option>DT</option><option>$</option></select>`) +
        field("peakPrice", `Heures pleines (${cur}/kWh)`, `<input name="peakPrice" type="number" min="0" step="0.01" value="${settings.peakPrice}">`) +
        field("offpeakPrice", `Heures creuses (${cur}/kWh)`, `<input name="offpeakPrice" type="number" min="0" step="0.01" value="${settings.offpeakPrice}">`) +
        field("peakStart", "Début heures pleines", `<input name="peakStart" type="number" min="0" max="24" value="${settings.peakStart}">`) +
        field("peakEnd", "Fin heures pleines", `<input name="peakEnd" type="number" min="0" max="24" value="${settings.peakEnd}">`) +
        field("co2Factor", "Facteur CO2 (kg/kWh)", `<input name="co2Factor" type="number" min="0" step="0.01" value="${settings.co2Factor}">`) +
        `</form>`,
      ui.note("Valeurs d'exemple : remplacez-les par celles de votre contrat et de votre fournisseur. Tous les montants de cette page sont des <b>estimations</b>, pas une facture.")
    ) +
    `<div style="margin-top:16px">` +
    ui.cards([
      ui.card("Coût estimé sur la période", fmt(totalCost, 0), cur, `${a.completeDays(measurements).length} jours complets · estimation`, "actual"),
      weekdayCard,
      peakCard,
      ui.card("CO2 estimé", fmt(tonnes, 1), "t CO2e", `Facteur ${fmt(settings.co2Factor, 3)} kg / kWh`, "actual"),
    ]) +
    `</div>` +
    ui.panel("Coût estimé par jour", ui.chartBox("chart-costs"), days.every((d) => d.complete) ? "" : ui.note("Le premier et le dernier jour du fichier sont incomplets : leur coût est partiel.")) +
    `<div class="row">` +
    ui.panel("Les heures les plus chères", top.length ? ui.table(["Heure", "Énergie moyenne", "Coût moyen", "Plage"], topRows, [1, 2]) : ui.note("Aucune journée complète à analyser."), top.length ? ui.note("Moyenne sur les jours complets ; décaler une production vers les heures creuses réduit le coût.") : "") +
    ui.panel("Émissions de CO2", ui.facts(co2Facts)) +
    `</div>`;

  document.querySelector("#tariff [name=currency]").value = cur;
  barChart(
    "chart-costs",
    days.map((d) => `${DAY_NAMES[weekday(d.day)]} ${ddmm(d.day)}`),
    [
      { label: `Heures pleines (${cur})`, data: days.map((d) => d.peakCost), backgroundColor: COLORS.forecast },
      { label: `Heures creuses (${cur})`, data: days.map((d) => d.offpeakCost), backgroundColor: COLORS.actual },
    ],
    { scales: { x: { stacked: true }, y: { stacked: true } } }
  );

  document.getElementById("tariff").addEventListener("change", (event) => {
    const { name, value } = event.target;
    settings[name] = name === "currency" ? value : Number(value);
    render(state);
  });
}

function field(name, label, control) {
  return `<div><label for="${name}">${label}</label>${control}</div>`;
}
