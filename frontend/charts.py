"""Graphiques Plotly du tableau de bord, avec un style commun.

Couleurs : bleu = prévision (couleur principale), gris = réel,
rouge-orangé = alerte. Chaque axe porte son unité.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

PRIMARY: str = "#2a78d6"
ALERT: str = "#d9480f"
ACTUAL: str = "#52514e"
GRID: str = "#e6e8ec"
UNIT_15MIN: str = "kWh / 15 min"
PLOTLY_CONFIG: dict = {"displaylogo": False, "locale": "fr"}


def style(fig: go.Figure, y_title: str, height: int = 360) -> go.Figure:
    """Applique le style commun (fond blanc, grille légère, légende en haut).

    Args:
        fig: Figure à styliser.
        y_title: Titre de l'axe vertical, avec son unité.
        height: Hauteur en pixels.

    Returns:
        La figure stylisée.
    """
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        font={"family": "sans-serif", "size": 13, "color": "#1f2328"},
        separators=", ",  # virgule décimale, espace pour les milliers
    )
    fig.update_yaxes(title_text=y_title, gridcolor=GRID, zeroline=False)
    fig.update_xaxes(gridcolor=GRID)
    return fig


def recent_with_forecast(
    history: pd.DataFrame, target: pd.Timestamp | None, forecast: float | None
) -> go.Figure:
    """Consommation réelle récente, avec la prévision à 1 h si elle existe.

    Args:
        history: Mesures (colonnes ``timestamp`` et ``usage_kwh``).
        target: Instant prévu (``None`` si l'API est indisponible).
        forecast: Valeur prévue en kWh / 15 min.

    Returns:
        La figure.
    """
    fig = go.Figure()
    fig.add_scatter(
        x=history["timestamp"],
        y=history["usage_kwh"],
        name="Réel",
        mode="lines",
        line={"color": ACTUAL, "width": 1.6},
        hovertemplate="%{y:.2f} kWh<extra>Réel</extra>",
    )
    if target is not None and forecast is not None:
        last = history.iloc[-1]
        fig.add_scatter(
            x=[last["timestamp"], target],
            y=[last["usage_kwh"], forecast],
            name="Prévision à 1 h",
            mode="lines+markers",
            line={"color": PRIMARY, "width": 2, "dash": "dot"},
            marker={"size": [0, 11], "color": PRIMARY},
            hovertemplate="%{y:.2f} kWh<extra>Prévision</extra>",
        )
    return style(fig, UNIT_15MIN)
