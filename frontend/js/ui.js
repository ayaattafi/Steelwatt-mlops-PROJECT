// Petits composants HTML : cartes, tableaux, constats, bandeau.

import { escapeHtml, fmt, NO_DATA, ddmmyyyy, hhmm } from "./format.js";
import { horizonLabel } from "./api.js";

export const UNIT = "kWh / 15 min";

export function card(title, value, unit = "", foot = "", accent = "") {
  let shown = `<span class="value">${escapeHtml(value)}`;
  if (unit) shown += `<small>${escapeHtml(unit)}</small>`;
  shown += "</span>";
  return `<div class="card ${accent}"><div class="title">${escapeHtml(title)}</div>${shown}<div class="foot">${foot}</div></div>`;
}

export function emptyCard(title, foot, accent = "") {
  return card(title, NO_DATA, "", foot, accent);
}

export function cards(items) {
  return `<div class="cards">${items.join("")}</div>`;
}

export function panel(title, body, extra = "") {
  return `<section class="panel"><h3>${title}</h3>${body}${extra}</section>`;
}

export function chartBox(id, small = false) {
  return `<div class="chart ${small ? "small" : ""}"><canvas id="${id}"></canvas></div>`;
}

export function note(text) {
  return `<p class="note">${text}</p>`;
}

export function table(headers, rows, numeric = []) {
  let html = "<table><thead><tr>";
  headers.forEach((h, i) => {
    html += `<th class="${numeric.includes(i) ? "num" : ""}">${h}</th>`;
  });
  html += "</tr></thead><tbody>";
  for (const row of rows) {
    html += "<tr>";
    row.forEach((cell, i) => {
      html += `<td class="${numeric.includes(i) ? "num" : ""}">${cell}</td>`;
    });
    html += "</tr>";
  }
  return html + "</tbody></table>";
}

export function facts(items) {
  let html = '<ul class="facts">';
  for (const [icon, title, text] of items) {
    html += `<li><b>${icon} ${title}</b>${text}</li>`;
  }
  return html + "</ul>";
}

export function levelClass(level) {
  if (level === "Alerte") return "alert";
  if (level === "Attention") return "warning";
  return "ok";
}

export function servicePill(service) {
  if (service.online) {
    const horizon = horizonLabel(service.horizonMinutes);
    return `<span class="pill ok">● Service en ligne${horizon ? " · prévision à " + horizon : ""}</span>`;
  }
  return '<span class="pill off">● Prévisions indisponibles</span>';
}

export function banner(title, measurements, service) {
  const first = measurements[0].date;
  const last = measurements[measurements.length - 1].date;
  const period = `${ddmmyyyy(first)} ${hhmm(first)} → ${ddmmyyyy(last)} ${hhmm(last)}`;
  return `<div class="banner"><h1>${title}</h1><span class="note">${period}</span>${servicePill(service)}</div>`;
}

// Message affiché quand l'API ou les prévisions sont en défaut.
export function serviceWarning(state) {
  if (!state.service.online) {
    return `<div class="message">Le service de prévision ne répond pas : seules les mesures réelles sont affichées.</div>`;
  }
  if (state.forecastError) {
    return `<div class="message">Prévisions indisponibles : ${escapeHtml(state.forecastError)}</div>`;
  }
  return "";
}

export function pct(value, digits = 0) {
  return `${fmt(value, digits, true)} %`;
}
