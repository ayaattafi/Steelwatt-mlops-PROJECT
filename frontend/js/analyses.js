// Calculs du tableau de bord, sans affichage ; aucune prévision n'est faite ici.

import { toKey } from "./csv.js";
import { weekday } from "./format.js";

export const STEP_MS = 15 * 60 * 1000;
export const STEPS_PER_DAY = 96;
export const MIN_BASE_FOR_PERCENT = 1.0;
export const ATTENTION_RATIO = 0.8;
export const NORMAL = "Normal";
export const ATTENTION = "Attention";
export const ALERT = "Alerte";
export const NIGHT_HOURS = [0, 6];
export const LOAD_LABELS = {
  Light_Load: "Charge légère",
  Medium_Load: "Charge moyenne",
  Maximum_Load: "Charge maximale",
};
export const FEATURE_DESCRIPTIONS = {
  Usage_kWh: "Consommation du dernier quart d'heure",
  rolling_mean_4: "Consommation moyenne de la dernière heure",
  "Lagging_Current_Reactive.Power_kVarh": "Énergie réactive inductive (kVarh)",
  Leading_Current_Reactive_Power_kVarh: "Énergie réactive capacitive (kVarh)",
  Lagging_Current_Power_Factor: "Facteur de puissance inductif (%)",
  Leading_Current_Power_Factor: "Facteur de puissance capacitif (%)",
  NSM: "Heure de la dernière mesure (secondes depuis minuit)",
  NSM_target: "Heure de l'instant prévu",
  WeekStatus: "Jour ouvré ou week-end",
  Day_of_week: "Jour de la semaine",
  Load_Type: "Type de charge",
};

// L'horodatage marque la fin de l'intervalle : 00:00 couvre 23:45-00:00.
export function intervalStart(date) {
  return new Date(date.getTime() - STEP_MS);
}

export function dayOf(date) {
  const start = intervalStart(date);
  return new Date(start.getFullYear(), start.getMonth(), start.getDate());
}

export function hourOf(date) {
  return intervalStart(date).getHours();
}

function mean(values) {
  if (!values.length) return null;
  return values.reduce((a, b) => a + b, 0) / values.length;
}

function sum(values) {
  return values.reduce((a, b) => a + b, 0);
}

export function lastHours(measurements, hours) {
  const end = measurements[measurements.length - 1].date.getTime();
  const from = end - hours * 3600 * 1000;
  return measurements.filter((m) => m.date.getTime() > from);
}

export function latestReading(measurements) {
  return measurements[measurements.length - 1];
}

export function peak(measurements, hours = 24) {
  let best = null;
  for (const m of lastHours(measurements, hours)) {
    if (best === null || m.usage_kwh > best.usage_kwh) best = m;
  }
  return best;
}

export function variation(current, forecast) {
  const delta = forecast - current;
  let pct = null;
  if (current >= MIN_BASE_FOR_PERCENT) pct = (100 * delta) / current;
  return { delta, pct };
}

export function energy(measurements) {
  return sum(measurements.map((m) => m.usage_kwh));
}

export function energyVsPrevious(measurements, hours = 24) {
  const end = measurements[measurements.length - 1].date.getTime();
  const span = hours * 3600 * 1000;
  const current = energy(measurements.filter((m) => m.date.getTime() > end - span));
  const before = measurements.filter(
    (m) => m.date.getTime() > end - 2 * span && m.date.getTime() <= end - span
  );
  if (before.length < hours * 4) return { current, previous: null, pct: null };
  const previous = energy(before);
  let pct = null;
  if (previous > 0) pct = (100 * (current - previous)) / previous;
  return { current, previous, pct };
}

// Table instant prévu -> valeur prévue, pour retrouver vite une prévision.
export function forecastMap(forecasts) {
  const map = new Map();
  for (const f of forecasts) map.set(f.target, f.value);
  return map;
}

// Paires (réel, prévu) pour les mesures dont l'instant a été prévu.
export function joinForecasts(measurements, byTarget) {
  const pairs = [];
  for (const m of measurements) {
    if (byTarget.has(m.timestamp)) {
      pairs.push({ date: m.date, actual: m.usage_kwh, predicted: byTarget.get(m.timestamp) });
    }
  }
  return pairs;
}

export function errorMetrics(pairs) {
  if (!pairs.length) return null;
  const errors = pairs.map((p) => p.predicted - p.actual);
  const mae = mean(errors.map(Math.abs));
  const rmse = Math.sqrt(mean(errors.map((e) => e * e)));
  return { mae, rmse, n: pairs.length };
}

export function recentAccuracy(measurements, byTarget, hours = 24) {
  return errorMetrics(joinForecasts(lastHours(measurements, hours), byTarget));
}

// Mesures des jours complets (96 quarts d'heure), avec jour, heure et jour de semaine.
export function completeRows(measurements) {
  const counts = new Map();
  for (const m of measurements) {
    const key = toKey(dayOf(m.date));
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  const rows = [];
  for (const m of measurements) {
    const day = dayOf(m.date);
    const key = toKey(day);
    if (counts.get(key) === STEPS_PER_DAY) {
      rows.push({ ...m, day, dayKey: key, hour: hourOf(m.date), weekday: weekday(day) });
    }
  }
  return rows;
}

export function completeDays(measurements) {
  const seen = new Map();
  for (const r of completeRows(measurements)) seen.set(r.dayKey, r.day);
  return [...seen.values()].sort((a, b) => a - b);
}

export function usualPeakHour(measurements) {
  const rows = completeRows(measurements).filter((r) => r.weekday < 5);
  if (!rows.length) return null;
  const byHour = groupMean(rows, (r) => r.hour);
  let hour = null;
  for (const [h, value] of byHour) {
    if (hour === null || value > byHour.get(hour)) hour = h;
  }
  const days = new Set(rows.map((r) => r.dayKey)).size;
  return { hour, meanKwh: byHour.get(hour), days };
}

function groupMean(rows, keyOf) {
  const groups = new Map();
  for (const r of rows) {
    const key = keyOf(r);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(r.usage_kwh);
  }
  const result = new Map();
  for (const [key, values] of groups) result.set(key, mean(values));
  return result;
}

export function dailyEnergy(measurements, days = 7) {
  const groups = new Map();
  for (const m of measurements) {
    const day = dayOf(m.date);
    const key = toKey(day);
    if (!groups.has(key)) groups.set(key, { day, energy: 0, count: 0 });
    groups.get(key).energy += m.usage_kwh;
    groups.get(key).count += 1;
  }
  const rows = [...groups.values()].sort((a, b) => a.day - b.day).slice(-days);
  for (const r of rows) r.complete = r.count === STEPS_PER_DAY;
  return rows;
}

export function alertLevel(value, threshold) {
  if (value >= threshold) return ALERT;
  if (value >= ATTENTION_RATIO * threshold) return ATTENTION;
  return NORMAL;
}

// Seuil proposé : 90e centile du réel, arrondi aux 5 kWh supérieurs.
export function defaultThreshold(measurements) {
  const values = measurements.map((m) => m.usage_kwh).sort((a, b) => a - b);
  const position = 0.9 * (values.length - 1);
  const low = Math.floor(position);
  const high = Math.min(low + 1, values.length - 1);
  const value = values[low] + (values[high] - values[low]) * (position - low);
  return Math.max(5, 5 * Math.ceil(value / 5));
}

export function exceedances(measurements, byTarget, threshold, hours = 24 * 7) {
  const window = lastHours(measurements, hours);
  const pairs = joinForecasts(window, byTarget);
  let anticipated = 0;
  let falseAlarms = 0;
  for (const p of pairs) {
    const realOver = p.actual >= threshold;
    const forecastOver = p.predicted >= threshold;
    if (realOver && forecastOver) anticipated += 1;
    if (!realOver && forecastOver) falseAlarms += 1;
  }
  const actual = window.filter((m) => m.usage_kwh >= threshold).length;
  return { actual, anticipated, falseAlarms, compared: pairs.length };
}

// Réel et prévu par quart d'heure d'un jour, avec l'écart prévu - réel.
export function dayComparison(measurements, byTarget, day) {
  const key = toKey(day);
  const rows = [];
  for (const m of measurements) {
    if (toKey(dayOf(m.date)) !== key) continue;
    const predicted = byTarget.has(m.timestamp) ? byTarget.get(m.timestamp) : null;
    rows.push({
      date: m.date,
      actual: m.usage_kwh,
      predicted,
      gap: predicted === null ? null : predicted - m.usage_kwh,
    });
  }
  return rows;
}

export function errorsByHour(comparison) {
  const known = comparison.filter((r) => r.predicted !== null);
  const groups = new Map();
  for (const r of known) {
    const hour = hourOf(r.date);
    if (!groups.has(hour)) groups.set(hour, []);
    groups.get(hour).push(Math.abs(r.gap));
  }
  return [...groups.entries()].sort((a, b) => a[0] - b[0]).map(([hour, v]) => ({ hour, mae: mean(v) }));
}

export function largestGaps(comparison, count = 5) {
  return comparison
    .filter((r) => r.predicted !== null)
    .sort((a, b) => Math.abs(b.gap) - Math.abs(a.gap))
    .slice(0, count);
}

// CSV de la journée pour un tableur français (« ; » et virgule décimale).
export function toExport(comparison) {
  const lines = ["horodatage;reel_kwh;prevu_kwh;ecart_kwh"];
  for (const r of comparison) {
    const stamp = toKey(r.date).replace("T", " ");
    const cell = (v) => (v === null ? "" : v.toFixed(3).replace(".", ","));
    lines.push(`${stamp};${cell(r.actual)};${cell(r.predicted)};${cell(r.gap)}`);
  }
  return "\ufeff" + lines.join("\n");
}

// Énergie moyenne par heure (kWh), tableau 7 jours x 24 heures.
export function weekdayHourHeatmap(measurements) {
  const perDayHour = new Map();
  for (const r of completeRows(measurements)) {
    const key = `${r.dayKey}|${r.weekday}|${r.hour}`;
    perDayHour.set(key, (perDayHour.get(key) ?? 0) + r.usage_kwh);
  }
  const table = Array.from({ length: 7 }, () => Array(24).fill(null));
  const groups = new Map();
  for (const [key, total] of perDayHour) {
    const [, wd, hour] = key.split("|");
    const cell = `${wd}|${hour}`;
    if (!groups.has(cell)) groups.set(cell, []);
    groups.get(cell).push(total);
  }
  for (const [cell, values] of groups) {
    const [wd, hour] = cell.split("|").map(Number);
    table[wd][hour] = mean(values);
  }
  return table;
}

function dailyTotals(measurements) {
  const totals = new Map();
  for (const r of completeRows(measurements)) {
    if (!totals.has(r.dayKey)) totals.set(r.dayKey, { weekday: r.weekday, kwh: 0 });
    totals.get(r.dayKey).kwh += r.usage_kwh;
  }
  return [...totals.values()];
}

export function weekSplit(measurements) {
  const days = dailyTotals(measurements);
  const week = days.filter((d) => d.weekday < 5).map((d) => d.kwh);
  const weekend = days.filter((d) => d.weekday >= 5).map((d) => d.kwh);
  return {
    weekdayKwh: mean(week),
    weekendKwh: mean(weekend),
    weekdayDays: week.length,
    weekendDays: weekend.length,
  };
}

// Profil moyen d'une journée (kWh / 15 min), jours ouvrés et week-end.
export function weekProfiles(measurements) {
  const rows = completeRows(measurements);
  const week = groupMean(rows.filter((r) => r.weekday < 5), (r) => r.hour);
  const weekend = groupMean(rows.filter((r) => r.weekday >= 5), (r) => r.hour);
  const profile = [];
  for (let hour = 0; hour < 24; hour++) {
    profile.push({ hour, week: week.get(hour) ?? null, weekend: weekend.get(hour) ?? null });
  }
  return profile;
}

export function nightBase(measurements) {
  const night = completeRows(measurements).filter(
    (r) => r.hour >= NIGHT_HOURS[0] && r.hour < NIGHT_HOURS[1]
  );
  return mean(night.map((r) => r.usage_kwh));
}

export function loadTypeShares(measurements) {
  if (!measurements.length || measurements[0].load_type === undefined) return null;
  const groups = new Map();
  for (const m of measurements) {
    if (!groups.has(m.load_type)) groups.set(m.load_type, { kwh: 0, count: 0 });
    groups.get(m.load_type).kwh += m.usage_kwh;
    groups.get(m.load_type).count += 1;
  }
  const totalKwh = sum([...groups.values()].map((g) => g.kwh));
  const rows = [];
  for (const key of Object.keys(LOAD_LABELS)) {
    if (!groups.has(key)) continue;
    const g = groups.get(key);
    rows.push({
      label: LOAD_LABELS[key],
      kwh: g.kwh,
      energyShare: totalKwh > 0 ? (100 * g.kwh) / totalKwh : 0,
      timeShare: (100 * g.count) / measurements.length,
    });
  }
  return rows;
}

// Coût de chaque quart d'heure : énergie x prix de la plage horaire.
export function costs(measurements, tariff) {
  return measurements.map((m) => {
    const hour = hourOf(m.date);
    const peakHour = hour >= tariff.peakStart && hour < tariff.peakEnd;
    const price = peakHour ? tariff.peakPrice : tariff.offpeakPrice;
    return { date: m.date, day: dayOf(m.date), hour, kwh: m.usage_kwh, peak: peakHour, cost: m.usage_kwh * price };
  });
}

export function dailyCosts(measurements, tariff) {
  const groups = new Map();
  for (const c of costs(measurements, tariff)) {
    const key = toKey(c.day);
    if (!groups.has(key)) groups.set(key, { day: c.day, peakCost: 0, offpeakCost: 0, total: 0, count: 0 });
    const g = groups.get(key);
    if (c.peak) g.peakCost += c.cost;
    else g.offpeakCost += c.cost;
    g.total += c.cost;
    g.count += 1;
  }
  const rows = [...groups.values()].sort((a, b) => a.day - b.day);
  for (const r of rows) r.complete = r.count === STEPS_PER_DAY;
  return rows;
}

// Heures de la journée les plus coûteuses en moyenne (jours complets).
export function costliestHours(measurements, tariff, count = 5) {
  const complete = new Set(completeRows(measurements).map((r) => r.dayKey));
  const perDayHour = new Map();
  for (const c of costs(measurements, tariff)) {
    const dayKey = toKey(c.day);
    if (!complete.has(dayKey)) continue;
    const key = `${dayKey}|${c.hour}`;
    if (!perDayHour.has(key)) perDayHour.set(key, { hour: c.hour, kwh: 0, cost: 0, peak: c.peak });
    perDayHour.get(key).kwh += c.kwh;
    perDayHour.get(key).cost += c.cost;
  }
  const byHour = new Map();
  for (const v of perDayHour.values()) {
    if (!byHour.has(v.hour)) byHour.set(v.hour, { hour: v.hour, kwh: [], cost: [], peak: v.peak });
    byHour.get(v.hour).kwh.push(v.kwh);
    byHour.get(v.hour).cost.push(v.cost);
  }
  const rows = [...byHour.values()].map((h) => ({ hour: h.hour, kwh: mean(h.kwh), cost: mean(h.cost), peak: h.peak }));
  return rows.sort((a, b) => b.cost - a.cost).slice(0, count);
}

export function emissionsTonnes(kwh, factorKgPerKwh) {
  return (kwh * factorKgPerKwh) / 1000;
}

export function describeFeature(name) {
  if (name in FEATURE_DESCRIPTIONS) return FEATURE_DESCRIPTIONS[name];
  if (name.startsWith("lag_") && /^\d+$/.test(name.slice(4))) {
    const minutes = Number(name.slice(4)) * 15;
    const delay = minutes % 60 === 0 ? `${minutes / 60} h` : `${minutes} min`;
    return `Consommation ${delay} avant la dernière mesure`;
  }
  return name;
}
