// Graphiques Chart.js avec le thème sombre ; chaque page détruit les précédents.

export const COLORS = {
  forecast: "#FF7A1A",
  actual: "#4DA3FF",
  alert: "#FF4D4D",
  warning: "#FFC14D",
  muted: "#8A97A6",
  ok: "#3DD68C",
};

const charts = [];

Chart.defaults.color = "#B8C2CE";
Chart.defaults.borderColor = "#2A3747";
Chart.defaults.font.family = "system-ui, sans-serif";
Chart.defaults.plugins.legend.labels.boxWidth = 12;

export function destroyAll() {
  while (charts.length) charts.pop().destroy();
}

function make(canvasId, config) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return null;
  config.options = { responsive: true, maintainAspectRatio: false, ...config.options };
  const chart = new Chart(canvas, config);
  charts.push(chart);
  return chart;
}

export function lineChart(canvasId, labels, datasets, options = {}, plugins = []) {
  const styled = datasets.map((d) => ({
    borderWidth: 2,
    pointRadius: 0,
    tension: 0.25,
    spanGaps: false,
    ...d,
  }));
  return make(canvasId, { type: "line", data: { labels, datasets: styled }, options, plugins });
}

export function barChart(canvasId, labels, datasets, options = {}) {
  return make(canvasId, { type: "bar", data: { labels, datasets }, options });
}

export function scatterChart(canvasId, points, max) {
  return make(canvasId, {
    type: "scatter",
    data: {
      datasets: [
        { label: "Quart d'heure", data: points, backgroundColor: COLORS.forecast + "99", pointRadius: 3 },
        {
          label: "Prévision parfaite",
          type: "line",
          data: [
            { x: 0, y: 0 },
            { x: max, y: max },
          ],
          borderColor: COLORS.muted,
          borderDash: [6, 4],
          pointRadius: 0,
        },
      ],
    },
    options: {
      scales: {
        x: { title: { display: true, text: "Réel (kWh / 15 min)" }, min: 0, max },
        y: { title: { display: true, text: "Prévu (kWh / 15 min)" }, min: 0, max },
      },
    },
  });
}

// Plugin : lignes horizontales de seuil dessinées par-dessus le graphique.
export function thresholdLines(lines) {
  return {
    id: "thresholdLines",
    afterDraw(chart) {
      const { ctx, chartArea, scales } = chart;
      for (const line of lines) {
        const y = scales.y.getPixelForValue(line.value);
        if (y < chartArea.top || y > chartArea.bottom) continue;
        ctx.save();
        ctx.strokeStyle = line.color;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(chartArea.left, y);
        ctx.lineTo(chartArea.right, y);
        ctx.stroke();
        ctx.fillStyle = line.color;
        ctx.font = "12px system-ui";
        ctx.fillText(line.label, chartArea.left + 6, y - 4);
        ctx.restore();
      }
    },
  };
}
