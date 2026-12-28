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
    actual: pd.DataFrame,
    forecast: pd.DataFrame,
    horizon: str | None,
    threshold: float | None = None,
    attention: float | None = None,
) -> go.Figure:
    """Réel des dernières heures et prévisions de l'API sur la même fenêtre.

    Args:
        actual: Mesures (``timestamp``, ``usage_kwh``).
        forecast: Prévisions (``target_timestamp``, ``prediction_kwh``) dont
            l'instant prévu tombe dans la fenêtre ou juste après.
        horizon: Horizon du modèle (« 1 h »), pour la légende.
        threshold: Seuil d'alerte à tracer (rouge), facultatif.
        attention: Niveau « Attention » à tracer (jaune), facultatif.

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
            y=0,
            yref="paper",
            text="maintenant ",
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font={"color": style.MUTED, "size": 11},
        )
    for level, color, text in (
        (attention, style.WARNING, "attention"),
        (threshold, style.ALERT, "seuil d'alerte"),
    ):
        if level is not None:
            fig.add_hline(
                y=level,
                line={"color": color, "width": 1.2, "dash": "dash"},
                annotation_text=f"{text} · {level:.0f} kWh",
                annotation_position="top left",
                annotation_font={"color": color, "size": 11},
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


def gauge(
    value: float, threshold: float, attention: float, level_color: str
) -> go.Figure:
    """Jauge de la prévision avec zones Normal / Attention / Alerte.

    Args:
        value: Prévision (kWh / 15 min).
        threshold: Seuil d'alerte.
        attention: Début de la zone « Attention ».
        level_color: Couleur du niveau atteint (aiguille).

    Returns:
        La figure.
    """
    top = max(threshold * 1.4, value * 1.1)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={
                "valueformat": ".2f",
                "font": {"size": 30, "color": style.TEXT},
            },
            gauge={
                "axis": {
                    "range": [0, top],
                    "tickcolor": style.MUTED,
                    "tickfont": {"color": style.MUTED, "size": 11},
                },
                "bar": {"color": level_color, "thickness": 0.3},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, attention], "color": "rgba(63,182,139,0.18)"},
                    {"range": [attention, threshold], "color": "rgba(242,178,51,0.22)"},
                    {"range": [threshold, top], "color": "rgba(240,72,74,0.22)"},
                ],
                "threshold": {
                    "line": {"color": style.ALERT, "width": 3},
                    "thickness": 0.85,
                    "value": threshold,
                },
            },
        )
    )
    fig.update_layout(
        height=260,
        margin={"l": 24, "r": 24, "t": 16, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "sans-serif", "color": style.TEXT},
        separators=", ",
    )
    return fig


def actual_vs_forecast(comparison: pd.DataFrame, horizon: str | None) -> go.Figure:
    """Réel et prévu d'une journée, quart d'heure par quart d'heure.

    Args:
        comparison: Colonnes ``timestamp``, ``reel``, ``prevu``.
        horizon: Horizon du modèle (« 1 h »), pour la légende.

    Returns:
        La figure.
    """
    fig = go.Figure()
    fig.add_scatter(
        x=comparison["timestamp"],
        y=comparison["reel"],
        name="Réel",
        mode="lines",
        line={"color": style.ACTUAL, "width": 2},
        fill="tozeroy",
        fillcolor="rgba(77,163,255,0.08)",
        hovertemplate="%{y:.2f} kWh",
    )
    fig.add_scatter(
        x=comparison["timestamp"],
        y=comparison["prevu"],
        name=f"Prévu ({horizon} avant)" if horizon else "Prévu",
        mode="lines",
        line={"color": style.FORECAST, "width": 1.8},
        hovertemplate="%{y:.2f} kWh",
    )
    fig.update_xaxes(tickformat="%H:%M", hoverformat="%H:%M")
    return themed(fig, UNIT_15MIN)


def hourly_errors(errors: pd.DataFrame) -> go.Figure:
    """Écart moyen absolu par heure de la journée (barres).

    Args:
        errors: Colonnes ``hour`` (0-23) et ``mae``.

    Returns:
        La figure.
    """
    fig = go.Figure(
        go.Bar(
            x=errors["hour"],
            y=errors["mae"],
            marker={"color": "rgba(255,122,26,0.75)", "cornerradius": 4},
            customdata=(errors["hour"] + 1) % 24,
            hovertemplate="%{x} h – %{customdata} h : %{y:.2f} kWh<extra></extra>",
        )
    )
    fig.update_xaxes(
        tickmode="array",
        tickvals=list(range(0, 24, 3)),
        ticktext=[f"{h} h" for h in range(0, 24, 3)],
        range=[-0.5, 23.5],
        showspikes=False,
    )
    fig.update_layout(hovermode="closest", bargap=0.25)
    return themed(fig, "écart moyen (kWh / 15 min)", height=260)
