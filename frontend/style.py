"""Palette et feuille de style du tableau de bord (thème sombre)."""

from __future__ import annotations

import streamlit as st

BACKGROUND: str = "#0F1720"
CARD: str = "#1A2532"
CARD_BORDER: str = "#263445"
TEXT: str = "#E8EDF2"
MUTED: str = "#8FA3B8"
FORECAST: str = "#FF7A1A"  # orange acier : prévision
ACTUAL: str = "#4DA3FF"  # bleu : réel
ALERT: str = "#F0484A"  # rouge : alertes uniquement
WARNING: str = "#F2B233"  # jaune : « Attention »
OK: str = "#3FB68B"  # vert : service en ligne / statut normal
GRID: str = "#263445"

CSS: str = f"""
<style>
.block-container {{ padding-top: 3.6rem; padding-bottom: 2rem; max-width: 100%; }}
h1, h2, h3 {{ font-weight: 650; letter-spacing: .2px; }}
h3 {{ font-size: 1.05rem !important; margin: 0 0 .4rem 0 !important; }}
[data-testid="stVerticalBlockBorderWrapper"] {{
  background: {CARD}; border: 1px solid {CARD_BORDER} !important;
  border-radius: 14px !important;
}}
.sw-banner {{
  display: flex; flex-wrap: wrap; align-items: center; gap: .6rem 1.2rem;
  background: {CARD}; border: 1px solid {CARD_BORDER}; border-radius: 14px;
  padding: .75rem 1.1rem; margin-bottom: 1rem;
}}
.sw-banner-title {{ font-size: 1.25rem; font-weight: 700; color: {TEXT};
  margin-right: auto; }}
.sw-chip {{ color: {MUTED}; font-size: .86rem; white-space: nowrap; }}
.sw-chip b {{ color: {TEXT}; font-weight: 600; }}
.sw-pill {{ display: inline-flex; align-items: center; gap: .45rem;
  border-radius: 999px; padding: .22rem .75rem; font-size: .84rem;
  font-weight: 600; white-space: nowrap; }}
.sw-dot {{ width: .55rem; height: .55rem; border-radius: 50%; display: inline-block; }}
.sw-card {{
  background: {CARD}; border: 1px solid {CARD_BORDER}; border-radius: 14px;
  padding: .9rem 1.1rem 1rem; min-height: 158px; height: 100%;
  border-top: 3px solid var(--accent, {CARD_BORDER});
}}
.sw-card-label {{ color: {MUTED}; font-size: .74rem; font-weight: 600;
  text-transform: uppercase; letter-spacing: .06em; }}
.sw-card-value {{ color: {TEXT}; font-size: clamp(1.45rem, 2.1vw, 2.05rem);
  font-weight: 700; line-height: 1.25; margin: .35rem 0 .3rem; }}
.sw-unit {{ color: {MUTED}; font-size: .85rem; font-weight: 500; margin-left: .3rem;
  white-space: nowrap; display: inline-block; }}
.sw-card-foot {{ color: {MUTED}; font-size: .8rem; line-height: 1.35; }}
.sw-delta {{ font-weight: 700; margin-right: .35rem; }}
.sw-fact {{ display: flex; gap: .8rem; align-items: flex-start; padding: .55rem 0;
  border-bottom: 1px solid {CARD_BORDER}; }}
.sw-fact:last-child {{ border-bottom: none; }}
.sw-fact-icon {{ font-size: 1.25rem; line-height: 1.4; }}
.sw-fact-title {{ color: {MUTED}; font-size: .78rem; text-transform: uppercase;
  letter-spacing: .05em; }}
.sw-fact-text {{ color: {TEXT}; font-size: .95rem; }}
.sw-row {{ display: grid; grid-template-columns: 1fr auto auto; gap: 1rem;
  align-items: center; padding: .6rem 0; border-bottom: 1px solid {CARD_BORDER}; }}
.sw-row:last-child {{ border-bottom: none; }}
.sw-row-label {{ color: {MUTED}; font-size: .92rem; }}
.sw-row-value {{ color: {TEXT}; font-weight: 650; font-size: 1rem;
  white-space: nowrap; }}
.sw-table {{ width: 100%; border-collapse: collapse; font-size: .92rem;
  border: none !important; }}
.sw-table th, .sw-table td {{ border-left: none !important;
  border-right: none !important;
  border-top: none !important; background: transparent !important; }}
.sw-table th {{ color: {MUTED}; font-size: .74rem; font-weight: 600;
  text-transform: uppercase;
  letter-spacing: .05em; text-align: right; padding: .4rem .5rem;
  border-bottom: 1px solid {CARD_BORDER}; }}
.sw-table td {{ color: {TEXT}; text-align: right; padding: .55rem .5rem;
  border-bottom: 1px solid {CARD_BORDER}; white-space: nowrap; }}
.sw-table th:first-child, .sw-table td:first-child {{ text-align: left; }}
.sw-table tr:last-child td {{ border-bottom: none; }}
.sw-wrap-last td:first-child, .sw-wrap-last td:last-child {{ white-space: normal; }}
.sw-wrap-last td:last-child, .sw-wrap-last th:last-child {{ text-align: left;
  color: {MUTED}; font-size: .85rem; overflow-wrap: anywhere; }}
.sw-note {{ color: {MUTED} !important; font-size: .8rem !important; }}
</style>
"""


def inject() -> None:
    """Applique la feuille de style à la page courante."""
    st.markdown(CSS, unsafe_allow_html=True)
