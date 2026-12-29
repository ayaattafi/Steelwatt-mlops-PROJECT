// Formats français : « 1 234,56 », dates « 19/12 », heures « 07:15 ».

export const DAY_NAMES = ["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."];
export const NO_DATA = "—";

function pad(n) {
  return String(n).padStart(2, "0");
}

export function fmt(value, digits = 2, sign = false) {
  if (value === null || value === undefined || Number.isNaN(value)) return NO_DATA;
  const text = value.toLocaleString("fr-FR", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
  if (sign && value > 0) return "+" + text;
  return text;
}

export function hhmm(date) {
  return `${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

export function ddmm(date) {
  return `${pad(date.getDate())}/${pad(date.getMonth() + 1)}`;
}

export function ddmmyyyy(date) {
  return `${ddmm(date)}/${date.getFullYear()}`;
}

// Jour de la semaine avec lundi = 0.
export function weekday(date) {
  return (date.getDay() + 6) % 7;
}

export function dayLabel(date) {
  return `${DAY_NAMES[weekday(date)]} ${ddmmyyyy(date)}`;
}

export function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}
