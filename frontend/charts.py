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


ACTUAL_SCALE: list[list] = [
    [0.0, style.CARD],
    [0.45, "#2B6CB0"],
    [0.8, style.ACTUAL],
    [1.0, "#D6EAFF"],
]
DAY_NAMES_LONG: tuple[str, ...] = (
    "lundi",
    "mardi",
    "mercredi",
    "jeudi",
    "vendredi",
    "samedi",
    "dimanche",
)


def heatmap(table: pd.DataFrame) -> go.Figure:
    """Carte de chaleur : énergie moyenne par heure et jour de la semaine.

    Args:
        table: 7 lignes (lundi à dimanche) x 24 colonnes (heures), en kWh.

    Returns:
        La figure.
    """
    hours = [f"{h} h" for h in table.columns]
    days = [DAY_NAMES_LONG[d] for d in table.index]
    ends = [f"{(h + 1) % 24} h" for h in table.columns]
    fig = go.Figure(
        go.Heatmap(
            z=table.to_numpy(),
            x=hours,
            y=days,
            customdata=[ends] * len(days),
            colorscale=ACTUAL_SCALE,
            xgap=2,
            ygap=2,
            colorbar={
                "title": {"text": "kWh / h", "side": "right"},
                "outlinewidth": 0,
                "tickfont": {"color": style.MUTED},
            },
            hovertemplate="%{y}, %{x} – %{customdata} : %{z:.1f} kWh<extra></extra>",
            hoverongaps=False,
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False, title_text="")
    fig.update_xaxes(
        showgrid=False,
        showspikes=False,
        tickmode="array",
        tickvals=hours[::3],
        tickangle=0,
    )
    fig.update_layout(hovermode="closest")
    fig = themed(fig, "", height=340)
    fig.update_yaxes(title_text="", rangemode="normal")
    return fig


def week_profiles(profiles: pd.DataFrame) -> go.Figure:
    """Profil moyen d'une journée : jours ouvrés contre week-end.

    Args:
        profiles: Colonnes ``hour``, ``semaine`` et ``weekend`` (kWh / 15 min).

    Returns:
        La figure.
    """
    hours = [f"{h} h" for h in profiles["hour"]]
    fig = go.Figure()
    fig.add_scatter(
        x=hours,
        y=profiles["semaine"],
        name="Jours ouvrés",
        mode="lines",
        line={"color": style.ACTUAL, "width": 2.2, "shape": "spline"},
        hovertemplate="%{y:.1f} kWh",
    )
    fig.add_scatter(
        x=hours,
        y=profiles["weekend"],
        name="Week-end",
        mode="lines",
        line={"color": style.MUTED, "width": 2, "dash": "dot", "shape": "spline"},
        hovertemplate="%{y:.1f} kWh",
    )
    fig.update_xaxes(type="category", tickmode="array", tickvals=hours[::3])
    return themed(fig, "moyenne (kWh / 15 min)", height=280)


def load_shares(shares: pd.DataFrame) -> go.Figure:
    """Part du temps et de l'énergie par type de charge (barres horizontales).

    Args:
        shares: Colonnes ``label``, ``time_share`` et ``energy_share`` (%).

    Returns:
        La figure.
    """
    fig = go.Figure()
    for column, name, color in (
        ("time_share", "Part du temps", style.MUTED),
        ("energy_share", "Part de l'énergie", style.ACTUAL),
    ):
        fig.add_bar(
            y=shares["label"],
            x=shares[column],
            name=name,
            orientation="h",
            marker={"color": color, "cornerradius": 4},
            text=[f"{v:.0f} %" for v in shares[column]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y} : %{x:.1f} %<extra>" + name + "</extra>",
        )
    fig.update_layout(barmode="group", hovermode="closest", bargap=0.3)
    fig.update_yaxes(autorange="reversed", rangemode="normal", showgrid=False)
    top = float(shares[["time_share", "energy_share"]].to_numpy().max())
    fig.update_xaxes(
        range=[0, min(100.0, top * 1.25 + 5)], ticksuffix=" %", showspikes=False
    )
    fig = themed(fig, "", height=280)
    fig.update_yaxes(title_text="", rangemode="normal")
    return fig


def daily_cost(days: pd.DataFrame, currency: str) -> go.Figure:
    """Coût estimé par jour, empilé heures pleines / heures creuses.

    Args:
        days: Colonnes ``label``, ``peak_cost``, ``offpeak_cost``, ``complete``.
        currency: Symbole de la monnaie saisie.

    Returns:
        La figure.
    """
    notes = [
        label + ("" if full else " (journée incomplète)")
        for label, full in zip(days["label"], days["complete"])
    ]
    short = [f"{d:%d/%m}" for d in days["day"]]
    fig = go.Figure()
    for column, name, color in (
        ("offpeak_cost", "Heures creuses", "rgba(143,163,184,0.75)"),
        ("peak_cost", "Heures pleines", style.ACTUAL),
    ):
        fig.add_bar(
            x=short,
            y=days[column],
            name=name,
            marker={"color": color},
            customdata=notes,
            hovertemplate="%{customdata} : %{y:,.0f} " + currency,
        )
    fig.update_layout(barmode="stack", bargap=0.25)
    fig.update_xaxes(type="category", showspikes=False, tickangle=0, nticks=10)
    return themed(fig, f"coût estimé ({currency} / jour)", height=360)


def scatter_actual_predicted(pairs: pd.DataFrame) -> go.Figure:
    """Nuage réel contre prévu, avec la diagonale « prévision parfaite ».

    Args:
        pairs: Colonnes ``timestamp``, ``reel`` et ``prevu`` (kWh / 15 min).

    Returns:
        La figure.
    """
    top = float(max(pairs["reel"].max(), pairs["prevu"].max(), 1.0)) * 1.05
    fig = go.Figure()
    fig.add_scatter(
        x=[0, top],
        y=[0, top],
        name="Prévision parfaite",
        mode="lines",
        line={"color": style.MUTED, "width": 1.2, "dash": "dash"},
        hoverinfo="skip",
    )
    fig.add_scatter(
        x=pairs["reel"],
        y=pairs["prevu"],
        name="Quarts d'heure prévus",
        mode="markers",
        marker={"color": style.FORECAST, "size": 5, "opacity": 0.45},
        customdata=pairs["timestamp"].dt.strftime("%d/%m %H:%M"),
        hovertemplate="%{customdata}<br>réel %{x:.2f} kWh<br>prévu %{y:.2f} kWh"
        "<extra></extra>",
    )
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(
        title_text="réel (kWh / 15 min)",
        title_font={"color": style.MUTED, "size": 12},
        range=[0, top],
        showspikes=False,
    )
    fig = themed(fig, "prévu (kWh / 15 min)", height=420)
    fig.update_yaxes(range=[0, top])
    return fig
