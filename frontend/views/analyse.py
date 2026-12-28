"""Page « Analyse » : habitudes de consommation de l'usine.

Tout est calculé sur les mesures réelles (jours complets) : aucune prévision.
"""

from __future__ import annotations

import streamlit as st

import charts
import components
import services
import style
from analyses import (
    complete_days,
    energy,
    load_type_shares,
    night_base,
    week_profiles,
    week_split,
    weekday_hour_heatmap,
)
from components import NO_DATA, Card
from ui import number, require_measurements

measurements = require_measurements()
state = services.service_state()
components.banner("Analyse", measurements, state.online, state.horizon)

days = complete_days(measurements)
split = week_split(measurements)
night = night_base(measurements)

weekend_foot = "Aucun week-end complet"
if split.weekend_kwh is not None:
    weekend_foot = f"Moyenne sur {split.weekend_days} jours"
    if split.weekday_kwh:
        change = 100 * (split.weekend_kwh - split.weekday_kwh) / split.weekday_kwh
        weekend_foot = f"{number(change, 0, sign=True)} % par rapport à un jour ouvré"

components.cards(
    [
        Card(
            "Énergie sur la période",
            number(energy(measurements), 0),
            "kWh",
            f"{len(days)} jours complets analysés",
            accent=style.ACTUAL,
        ),
        Card(
            "Jour ouvré moyen",
            number(split.weekday_kwh, 0) if split.weekday_kwh is not None else NO_DATA,
            "kWh / jour" if split.weekday_kwh is not None else "",
            (
                f"Moyenne sur {split.weekday_days} jours (lun.–ven.)"
                if split.weekday_kwh is not None
                else "Aucun jour ouvré complet"
            ),
            accent=style.ACTUAL,
        ),
        Card(
            "Jour de week-end moyen",
            number(split.weekend_kwh, 0) if split.weekend_kwh is not None else NO_DATA,
            "kWh / jour" if split.weekend_kwh is not None else "",
            weekend_foot,
            accent=style.ACTUAL,
        ),
        Card(
            "Veille de nuit",
            number(night) if night is not None else NO_DATA,
            "kWh / 15 min" if night is not None else "",
            "Niveau moyen de 0 h à 6 h",
            accent=style.ACTUAL,
        ),
    ]
)

if not days:
    st.info("Aucune journée complète (96 quarts d'heure) : analyse impossible.")
    st.stop()

st.write("")
with st.container(border=True):
    st.markdown("### Énergie moyenne par heure et jour de la semaine")
    st.plotly_chart(
        charts.heatmap(weekday_hour_heatmap(measurements)),
        width="stretch",
        config=charts.PLOTLY_CONFIG,
    )
    st.markdown(
        '<span class="sw-note">Plus la case est claire, plus l\'usine consomme '
        "à cette heure-là. Cases vides : jour absent des données.</span>",
        unsafe_allow_html=True,
    )

left, right = st.columns(2)
with left.container(border=True, height="stretch"):
    st.markdown("### Semaine et week-end")
    st.plotly_chart(
        charts.week_profiles(week_profiles(measurements)),
        width="stretch",
        config=charts.PLOTLY_CONFIG,
    )

with right.container(border=True, height="stretch"):
    st.markdown("### Types de charge")
    shares = load_type_shares(measurements)
    if shares is None or shares.empty:
        st.markdown(
            '<p class="sw-note">Le fichier ne contient pas le type de charge '
            "(colonne facultative load_type).</p>",
            unsafe_allow_html=True,
        )
    else:
        st.plotly_chart(
            charts.load_shares(shares), width="stretch", config=charts.PLOTLY_CONFIG
        )
