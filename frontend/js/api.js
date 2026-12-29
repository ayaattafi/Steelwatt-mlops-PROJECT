// Client de l'API SteelWatt : le navigateur passe par le préfixe /api/ (proxy Nginx).

const PREFIX = "/api";
export const MAX_OBSERVATIONS = 2000;

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function request(path, options) {
  let response;
  try {
    response = await fetch(PREFIX + path, options);
  } catch {
    throw new ApiError("API injoignable.", null);
  }
  if (!response.ok) {
    let detail = `Erreur ${response.status} de l'API`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") {
        detail = body.detail;
      } else if (body.detail) {
        detail += " : " + JSON.stringify(body.detail).slice(0, 300);
      }
    } catch {
      // Réponse sans JSON : on garde le message générique.
    }
    throw new ApiError(detail, response.status);
  }
  return response.json();
}

export function health() {
  return request("/health");
}

export function modelInfo() {
  return request("/model-info");
}

export function predictBatch(observations) {
  return request("/predict/batch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ observations }),
  });
}

// Découpe n mesures en lots de 2 000 maximum qui se chevauchent de required - 1
// mesures : chaque instant est prévu une seule fois, sans trou.
export function planBatches(n, required, maxObs = MAX_OBSERVATIONS) {
  if (required < 1 || maxObs < required) {
    throw new Error("Taille de lot incompatible avec le passé nécessaire.");
  }
  const batches = [];
  let start = 0;
  while (n - start >= required) {
    const end = Math.min(n, start + maxObs);
    batches.push([start, end]);
    if (end === n) break;
    start = end - (required - 1);
  }
  return batches;
}

function toObservation(m) {
  return {
    timestamp: m.timestamp + ":00",
    usage_kwh: m.usage_kwh,
    lagging_reactive_power_kvarh: m.lagging_reactive_power_kvarh,
    leading_reactive_power_kvarh: m.leading_reactive_power_kvarh,
    lagging_power_factor: m.lagging_power_factor,
    leading_power_factor: m.leading_power_factor,
  };
}

// Une prévision par instant qui dispose d'assez de passé.
export async function forecasts(measurements, required) {
  const rows = [];
  for (const [start, end] of planBatches(measurements.length, required)) {
    const data = await predictBatch(measurements.slice(start, end).map(toObservation));
    for (const p of data.predictions) {
      rows.push({
        timestamp: p.timestamp.slice(0, 16),
        target: p.target_timestamp.slice(0, 16),
        value: Number(p.prediction_kwh),
      });
    }
  }
  return rows;
}

// État du service lu une fois : en ligne, description du modèle, horizon.
export async function serviceState() {
  const state = { online: false, health: null, info: null, error: null };
  try {
    state.health = await health();
    state.info = await modelInfo();
    state.online = Boolean(state.health.model_loaded);
  } catch (error) {
    state.error = error.message;
  }
  if (state.info) {
    state.horizonMinutes = state.info.horizon_minutes;
    state.horizonSteps = Math.floor(state.horizonMinutes / 15);
    state.required = state.info.required_observations;
  }
  return state;
}

export function horizonLabel(minutes) {
  if (!minutes || minutes <= 0) return null;
  if (minutes % 60 === 0) return `${minutes / 60} h`;
  return `${minutes} min`;
}
