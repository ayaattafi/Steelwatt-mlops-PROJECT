// Point d'entrée : source de données, état du service, prévisions, navigation.

import * as api from "./api.js";
import { forecastMap } from "./analyses.js";
import { destroyAll } from "./charts.js";
import { parseCsv } from "./csv.js";
import { ddmmyyyy, hhmm } from "./format.js";
import { servicePill } from "./ui.js";
import * as accueil from "./pages/accueil.js";
import * as prevision from "./pages/prevision.js";
import * as journee from "./pages/journee.js";
import * as analyse from "./pages/analyse.js";
import * as cout from "./pages/cout.js";
import * as modele from "./pages/modele.js";

const PAGES = { accueil, prevision, journee, analyse, cout, modele };

const state = {
  source: "",
  measurements: [],
  service: { online: false, info: null, health: null, error: null },
  forecasts: [],
  byTarget: new Map(),
  forecastError: null,
};

const main = document.getElementById("main");
const sourceSelect = document.getElementById("source");
const fileInput = document.getElementById("file");

function currentPage() {
  const name = location.hash.replace("#", "");
  return name in PAGES ? name : "accueil";
}

function renderPage() {
  const name = currentPage();
  for (const link of document.querySelectorAll("#nav a")) {
    link.classList.toggle("active", link.getAttribute("href") === `#${name}`);
  }
  destroyAll();
  if (!state.measurements.length) {
    main.innerHTML = '<p class="note">Aucune donnée chargée.</p>';
    return;
  }
  PAGES[name].render(state);
}

// Interroge l'API puis calcule les prévisions pour toutes les mesures chargées.
async function refreshForecasts() {
  main.innerHTML = '<p class="note">Calcul des prévisions…</p>';
  state.service = await api.serviceState();
  state.forecasts = [];
  state.forecastError = null;
  if (state.service.online) {
    try {
      state.forecasts = await api.forecasts(state.measurements, state.service.required);
    } catch (error) {
      state.forecastError = error.message;
    }
  }
  state.byTarget = forecastMap(state.forecasts);
  document.getElementById("service-pill").innerHTML = servicePill(state.service);
  renderPage();
}

async function loadText(text, source) {
  const errorBox = document.getElementById("data-error");
  errorBox.textContent = "";
  try {
    state.measurements = parseCsv(text);
  } catch (error) {
    errorBox.textContent = error.message;
    return;
  }
  state.source = source;
  const first = state.measurements[0].date;
  const last = state.measurements[state.measurements.length - 1].date;
  document.getElementById("period").textContent =
    `${state.measurements.length} mesures · ${ddmmyyyy(first)} ${hhmm(first)} → ${ddmmyyyy(last)} ${hhmm(last)}`;
  await refreshForecasts();
}

async function loadSample(name) {
  const response = await fetch(name);
  await loadText(await response.text(), name);
}

sourceSelect.addEventListener("change", () => {
  if (sourceSelect.value === "file") {
    fileInput.click();
  } else {
    loadSample(sourceSelect.value);
  }
});
fileInput.addEventListener("change", async () => {
  const file = fileInput.files[0];
  if (file) await loadText(await file.text(), file.name);
});
document.getElementById("refresh").addEventListener("click", refreshForecasts);
window.addEventListener("hashchange", renderPage);

loadSample(sourceSelect.value);
