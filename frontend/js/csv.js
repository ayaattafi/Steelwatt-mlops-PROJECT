// Lecture d'un CSV de mesures au pas de 15 min (mêmes colonnes que l'API).

export const API_COLUMNS = [
  "timestamp",
  "usage_kwh",
  "lagging_reactive_power_kvarh",
  "leading_reactive_power_kvarh",
  "lagging_power_factor",
  "leading_power_factor",
];
export const LOAD_TYPE = "load_type";

export class CsvFormatError extends Error {}

function pad(n) {
  return String(n).padStart(2, "0");
}

// Clé d'un instant : « 2018-12-31T07:00 » (heure locale, sans secondes).
export function toKey(date) {
  return (
    `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}` +
    `T${pad(date.getHours())}:${pad(date.getMinutes())}`
  );
}

export function parseDate(text) {
  const date = new Date(text.trim().replace(" ", "T"));
  if (Number.isNaN(date.getTime())) {
    throw new CsvFormatError(
      "La colonne timestamp contient des dates illisibles (format attendu : 2018-12-31 07:00:00)."
    );
  }
  return date;
}

export function parseCsv(text) {
  const lines = text.split(/\r?\n/).filter((line) => line.trim() !== "");
  if (lines.length < 2) {
    throw new CsvFormatError("Le fichier ne contient aucune mesure.");
  }
  const header = lines[0].split(",").map((h) => h.trim());
  const missing = API_COLUMNS.filter((c) => !header.includes(c));
  if (missing.length) {
    throw new CsvFormatError(
      `Colonnes manquantes : ${missing.join(", ")}. Colonnes attendues : ${API_COLUMNS.join(", ")}.`
    );
  }
  const hasLoadType = header.includes(LOAD_TYPE);
  const rows = [];
  for (let i = 1; i < lines.length; i++) {
    const cells = lines[i].split(",");
    const row = {};
    for (const column of API_COLUMNS) {
      const cell = (cells[header.indexOf(column)] ?? "").trim();
      if (cell === "") {
        throw new CsvFormatError(
          `Valeurs manquantes à la ligne ${i + 1} du fichier (la ligne 1 est l'en-tête).`
        );
      }
      if (column === "timestamp") {
        row.date = parseDate(cell);
        row.timestamp = toKey(row.date);
      } else {
        row[column] = Number(cell);
        if (Number.isNaN(row[column])) {
          throw new CsvFormatError(`Valeur non numérique à la ligne ${i + 1} (${column}).`);
        }
      }
    }
    if (hasLoadType) {
      row.load_type = (cells[header.indexOf(LOAD_TYPE)] ?? "").trim();
    }
    rows.push(row);
  }
  rows.sort((a, b) => a.date - b.date);
  return rows;
}
