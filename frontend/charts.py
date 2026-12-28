"""Graphiques Plotly du tableau de bord, avec un style commun (thème sombre).

Couleurs : bleu = réel, orange = prévision, rouge = alerte uniquement.
Chaque axe porte son unité ; infobulles groupées ; zoom à la souris
(double-clic pour revenir à la vue complète).
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

import style

UNIT_15MIN: str = "kWh / 15 min"
PLOTLY_CONFIG: dict = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"],
}


def themed(fig: go.Figure, y_title: str, height: int = 380) -> go.Figure:
    """Applique le style commun : fond transparent, grille discrète, légende en haut.

    Args:
        fig: Figure à styliser.
        y_title: Titre de l'axe vertical, avec son unité.
        height: Hauteur en pixels.

    Returns:
        La figure stylisée.
    """
    fig.update_layout(
        height=height,
        margin={"l": 8, "r": 8, "t": 24, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        hoverlabel={"bgcolor": style.CARD, "bordercolor": style.CARD_BORDER},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
        },
        font={"family": "sans-serif", "size": 13, "color": style.TEXT},
        separators=", ",  # virgule décimale, espace pour les milliers
        dragmode="zoom",
    )
    fig.update_yaxes(
        title_text=y_title,
        title_font={"color": style.MUTED, "size": 12},
        gridcolor=style.GRID,
        zeroline=False,
        rangemode="tozero",
    )
    fig.update_xaxes(gridcolor=style.GRID, showspikes=True, spikecolor=style.MUTED)
    return fig


def day_with_forecast(
    actual: pd.DataFrame, forecast: pd.DataFrame, horizon: str | None
) -> go.Figure:
    """Réel des dernières heures et prévisions de l'API sur la même fenêtre.

    Args:
        actual: Mesures (``timestamp``, ``usage_kwh``).
        forecast: Prévisions (``target_timestamp``, ``prediction_kwh``) dont
            l'instant prévu tombe dans la fenêtre ou juste après.
        horizon: Horizon du modèle (« 1 h »), pour la légende.

    Returns:
        La figure.
    """
    fig = go.Figure()
    fig.add_scatter(
        x=actual["timestamp"],
        y=actual["usage_kwh"],
        name="Réel",
        mode="lines",
        line={"color": style.ACTUAL, "width": 2},
        fill="tozeroy",
        fillcolor="rgba(77,163,255,0.08)",
        hovertemplate="%{y:.2f} kWh",
    )
    if not forecast.empty:
        last_real = actual["timestamp"].iloc[-1]
        past = forecast[forecast["target_timestamp"] <= last_real]
        future = forecast[forecast["target_timestamp"] >= last_real]
        label = f"Prévision ({horizon} avant)" if horizon else "Prévision"
        fig.add_scatter(
            x=past["target_timestamp"],
            y=past["prediction_kwh"],
            name=label,
            mode="lines",
            line={"color": style.FORECAST, "width": 1.6},
            hovertemplate="%{y:.2f} kWh",
        )
        fig.add_scatter(
            x=future["target_timestamp"],
            y=future["prediction_kwh"],
            name="À venir",
            mode="lines+markers",
            line={"color": style.FORECAST, "width": 2.4, "dash": "dot"},
            marker={"size": 7},
            hovertemplate="%{y:.2f} kWh",
        )
        fig.add_vline(
            x=last_real, line={"color": style.MUTED, "width": 1, "dash": "dash"}
        )
        fig.add_annotation(
            x=last_real,
            y=1,
            yref="paper",
            text="maintenant",
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font={"color": style.MUTED, "size": 11},
        )
    fig.update_xaxes(tickformat="%H:%M\n%d/%m", hoverformat="%d/%m %H:%M")
    return themed(fig, UNIT_15MIN)


def daily_energy(days: pd.DataFrame) -> go.Figure:
    """Énergie réelle par jour (barres), jours incomplets en plus clair.

    Args:
        days: Colonnes ``label`` (« jeu. 13/12 »), ``energy_kwh`` et
            ``complete`` (bool).

    Returns:
        La figure.
    """
    colors = [
        style.ACTUAL if full else "rgba(77,163,255,0.4)" for full in days["complete"]
    ]
    notes = ["" if full else " (journée incomplète)" for full in days["complete"]]
    fig = go.Figure(
        go.Bar(
            x=days["label"],
            y=days["energy_kwh"],
            marker={"color": colors, "cornerradius": 6},
            customdata=notes,
            hovertemplate="%{y:,.0f} kWh%{customdata}<extra></extra>",
        )
    )
    fig.update_xaxes(type="category", showspikes=False, tickangle=0)
    fig.update_layout(hovermode="closest", bargap=0.35)
    return themed(fig, "kWh / jour", height=250)
