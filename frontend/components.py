"""Composants visuels communs : bandeau, cartes de chiffres clés, constats.

Ces composants n'affichent que des valeurs déjà calculées ; ils ne font aucun
appel au service de prévision. Le texte est échappé avant affichage.
"""

from __future__ import annotations

import html
from dataclasses import dataclass

import pandas as pd
import streamlit as st

import style
from analyses import period_label

NO_DATA: str = "—"


@dataclass(frozen=True)
class Card:
    """Carte de chiffre clé.

    Args:
        label: Intitulé court.
        value: Valeur formatée (sans unité), ou ``—`` si indisponible.
        unit: Unité affichée à côté de la valeur.
        foot: Origine ou précision (une ligne).
        accent: Couleur du liseré (réel, prévision, alerte...).
        delta: Variation affichée avant la note (ex. « ▲ +14 % »).
        delta_color: Couleur de la variation.
    """

    label: str
    value: str
    unit: str = ""
    foot: str = ""
    accent: str = style.CARD_BORDER
    delta: str = ""
    delta_color: str = style.MUTED


def card_html(card: Card) -> str:
    """HTML d'une carte (testable sans Streamlit)."""
    esc = html.escape
    delta = (
        f'<span class="sw-delta" style="color:{card.delta_color}">'
        f"{esc(card.delta)}</span>"
        if card.delta
        else ""
    )
    unit = f'<span class="sw-unit">{esc(card.unit)}</span>' if card.unit else ""
    return (
        f'<div class="sw-card" style="--accent:{card.accent}">'
        f'<div class="sw-card-label">{esc(card.label)}</div>'
        f'<div class="sw-card-value">{esc(card.value)}{unit}</div>'
        f'<div class="sw-card-foot">{delta}{esc(card.foot)}</div></div>'
    )


def cards(items: list[Card]) -> None:
    """Affiche une rangée de cartes de même hauteur."""
    for column, item in zip(st.columns(len(items)), items):
        column.markdown(card_html(item), unsafe_allow_html=True)


def service_pill(online: bool | None, horizon: str | None) -> str:
    """Pastille d'état du service de prévision (HTML)."""
    if online is None:
        color, text = style.MUTED, "État du service inconnu"
    elif online:
        color = style.OK
        text = "Prévision en service" + (f" · horizon {horizon}" if horizon else "")
    else:
        color, text = style.ALERT, "Prévision indisponible"
    return (
        f'<span class="sw-pill" style="background:{color}22;color:{color}">'
        f'<span class="sw-dot" style="background:{color}"></span>'
        f"{html.escape(text)}</span>"
    )


def banner(
    title: str,
    measurements: pd.DataFrame,
    online: bool | None,
    horizon: str | None,
) -> None:
    """Bandeau de page : titre, période des données et état du service."""
    count = f"{len(measurements):,}".replace(",", " ")
    st.markdown(
        '<div class="sw-banner">'
        f'<span class="sw-banner-title">{html.escape(title)}</span>'
        f'<span class="sw-chip">Période <b>{period_label(measurements)}</b></span>'
        f'<span class="sw-chip"><b>{count}</b> mesures · pas de 15 min</span>'
        f"{service_pill(online, horizon)}</div>",
        unsafe_allow_html=True,
    )


@dataclass(frozen=True)
class Fact:
    """Constat chiffré présenté en une ligne."""

    icon: str
    title: str
    text: str


def facts(items: list[Fact]) -> None:
    """Liste de constats (icône, titre, phrase)."""
    rows = "".join(
        '<div class="sw-fact">'
        f'<div class="sw-fact-icon">{html.escape(f.icon)}</div><div>'
        f'<div class="sw-fact-title">{html.escape(f.title)}</div>'
        f'<div class="sw-fact-text">{html.escape(f.text)}</div></div></div>'
        for f in items
    )
    st.markdown(rows, unsafe_allow_html=True)


def friendly_error(error: str | None, status: int | None) -> str:
    """Message sans jargon pour les pages du tableau de bord.

    Le message technique complet reste visible sur la page Modèle.
    """
    if status is None:
        return (
            "Le service de prévision ne répond pas. Les mesures réelles restent "
            "affichées ; détails techniques sur la page Modèle."
        )
    if status == 503:
        return "Le service de prévision est démarré, mais aucun modèle n'est chargé."
    if status == 422 and error:
        detail = error.split(":", 1)[-1].strip()
        return f"Ces mesures ne peuvent pas être prévues : {detail}"
    return "Le service de prévision a renvoyé une erreur inattendue."


LEVEL_COLORS: dict[str, str] = {
    "Normal": style.OK,
    "Attention": style.WARNING,
    "Alerte": style.ALERT,
}


def level_color(level: str) -> str:
    """Couleur d'un niveau d'alerte (rouge réservé à « Alerte »)."""
    return LEVEL_COLORS.get(level, style.MUTED)


def level_pill(level: str) -> str:
    """Pastille colorée d'un niveau d'alerte (HTML)."""
    color = level_color(level)
    return (
        f'<span class="sw-pill" style="background:{color}22;color:{color}">'
        f'<span class="sw-dot" style="background:{color}"></span>'
        f"{html.escape(level)}</span>"
    )


@dataclass(frozen=True)
class Row:
    """Ligne d'un tableau simple : libellé, valeur, pastille de niveau."""

    label: str
    value: str
    level: str


def rows(items: list[Row]) -> None:
    """Petit tableau en lignes (heure, valeur, niveau)."""
    st.markdown(
        "".join(
            '<div class="sw-row">'
            f'<span class="sw-row-label">{html.escape(r.label)}</span>'
            f'<span class="sw-row-value">{html.escape(r.value)}</span>'
            f"{level_pill(r.level)}</div>"
            for r in items
        ),
        unsafe_allow_html=True,
    )


def table(
    headers: list[str],
    body: list[list[str]],
    colors: list[str] | None = None,
    wrap_last: bool = False,
) -> None:
    """Tableau simple : première colonne à gauche, chiffres alignés à droite.

    Args:
        headers: Intitulés des colonnes.
        body: Lignes de cellules déjà formatées.
        colors: Couleur facultative de chaque colonne (vide : couleur du texte).
        wrap_last: Dernière colonne en texte libre (aligné à gauche, à la ligne).
    """
    colors = colors or [""] * len(headers)
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    rows_html = "".join(
        "<tr>"
        + "".join(
            (
                f'<td style="color:{c}">{html.escape(v)}</td>'
                if c
                else f"<td>{html.escape(v)}</td>"
            )
            for v, c in zip(row, colors)
        )
        + "</tr>"
        for row in body
    )
    css = "sw-table sw-wrap-last" if wrap_last else "sw-table"
    st.markdown(
        f'<table class="{css}"><thead><tr>{head}</tr></thead>'
        f"<tbody>{rows_html}</tbody></table>",
        unsafe_allow_html=True,
    )
