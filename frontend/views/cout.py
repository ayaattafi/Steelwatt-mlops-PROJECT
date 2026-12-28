"""Page « Coût et CO2 » : estimations à partir des tarifs et du facteur saisis."""

from __future__ import annotations

import streamlit as st

import charts
import components
import services
import style
from analyses import (
    Tariff,
    complete_days,
    costliest_hours,
    costs,
    daily_costs,
    emissions_tonnes,
    energy,
    week_split,
)
from components import NO_DATA, Card, Fact
from ui import number, require_measurements

CURRENCIES = ("€", "DT", "$")
EXAMPLE_PEAK_PRICE = 0.20
EXAMPLE_OFFPEAK_PRICE = 0.12
EXAMPLE_PEAK_HOURS = (8, 20)
EXAMPLE_CO2_FACTOR = 0.45

measurements = require_measurements()
state = services.service_state()
components.banner("Coût et CO2", measurements, state.online, state.horizon)

with st.container(border=True):
    st.markdown("### Hypothèses de calcul")
    cols = st.columns([0.7, 1, 1, 1.6, 1.2], vertical_alignment="bottom")
    currency = cols[0].selectbox("Monnaie", CURRENCIES, key="cost_currency")
    peak_price = cols[1].number_input(
        f"Heures pleines ({currency}/kWh)",
        min_value=0.0,
        value=EXAMPLE_PEAK_PRICE,
        step=0.01,
        format="%.3f",
        key="cost_peak_price",
    )
    offpeak_price = cols[2].number_input(
        f"Heures creuses ({currency}/kWh)",
        min_value=0.0,
        value=EXAMPLE_OFFPEAK_PRICE,
        step=0.01,
        format="%.3f",
        key="cost_offpeak_price",
    )
    peak_start, peak_end = cols[3].slider(
        "Plage des heures pleines",
        min_value=0,
        max_value=24,
        value=EXAMPLE_PEAK_HOURS,
        format="%d h",
        key="cost_peak_hours",
    )
    factor = cols[4].number_input(
        "Facteur CO2 (kg/kWh)",
        min_value=0.0,
        value=EXAMPLE_CO2_FACTOR,
        step=0.01,
        format="%.3f",
        key="cost_co2_factor",
    )
    components.note(
        "Valeurs d'exemple : remplacez-les par celles de votre contrat et de votre "
        "fournisseur. Tous les montants de cette page sont des <b>estimations</b>, "
        "pas une facture."
    )

tariff = Tariff(peak_price, offpeak_price, peak_start, peak_end)
detail = costs(measurements, tariff)
days = daily_costs(measurements, tariff)
weekday_days = days[days["complete"] & (days["day"].dt.day_of_week < 5)]
total_cost = float(detail["cost"].sum())
total_kwh = energy(measurements)
tonnes = emissions_tonnes(total_kwh, factor)

if weekday_days.empty:
    weekday_card = Card("Jour ouvré moyen", NO_DATA, foot="Aucun jour ouvré complet")
else:
    weekday_card = Card(
        "Jour ouvré moyen",
        number(float(weekday_days["total"].mean()), 0),
        f"{currency} / jour",
        f"Moyenne sur {len(weekday_days)} jours · estimation",
        accent=style.ACTUAL,
    )
if total_cost and total_kwh:
    peak_cost_share = 100 * detail.loc[detail["peak"], "cost"].sum() / total_cost
    peak_energy_share = 100 * detail.loc[detail["peak"], "kwh"].sum() / total_kwh
    peak_card = Card(
        "Part en heures pleines",
        number(peak_cost_share, 0),
        "% du coût",
        f"{number(peak_energy_share, 0)} % de l'énergie "
        f"({peak_start}\u00a0h–{peak_end}\u00a0h)",
        accent=style.ACTUAL,
    )
else:
    peak_card = Card("Part en heures pleines", NO_DATA, foot="Aucune consommation")

components.cards(
    [
        Card(
            "Coût estimé sur la période",
            number(total_cost, 0),
            currency,
            f"{len(complete_days(measurements))} jours complets · estimation",
            accent=style.ACTUAL,
        ),
        weekday_card,
        peak_card,
        Card(
            "CO2 estimé",
            number(tonnes, 1),
            "t CO2e",
            f"Facteur {number(factor, 3)} kg / kWh",
            accent=style.ACTUAL,
        ),
    ]
)

st.write("")
with st.container(border=True):
    st.markdown("### Coût estimé par jour")
    st.plotly_chart(
        charts.daily_cost(days, currency), width="stretch", config=charts.PLOTLY_CONFIG
    )
    if not days["complete"].all():
        components.note(
            "Le premier et le dernier jour du fichier sont incomplets : "
            "leur coût est partiel."
        )

left, right = st.columns(2)
with left.container(border=True, height="stretch"):
    st.markdown("### Les heures les plus chères")
    top = costliest_hours(measurements, tariff)
    if top.empty:
        components.note("Aucune journée complète à analyser.")
    else:
        components.table(
            ["Heure", "Énergie moyenne", "Coût moyen", "Plage"],
            [
                [
                    f"{r.hour} h – {(r.hour + 1) % 24} h",
                    f"{number(r.kwh, 0)} kWh",
                    f"{number(r.cost, 2)} {currency}",
                    "pleine" if r.peak else "creuse",
                ]
                for r in top.itertuples()
            ],
            colors=["", style.ACTUAL, "", style.MUTED],
        )
        components.note(
            "Moyenne sur les jours complets ; décaler une production vers les "
            "heures creuses réduit le coût."
        )

with right.container(border=True, height="stretch"):
    st.markdown("### Émissions de CO2")
    split = week_split(measurements)
    facts = [
        Fact(
            "🏭",
            "Sur la période",
            f"{number(tonnes, 1)} t CO2e pour {number(total_kwh, 0)} kWh consommés.",
        )
    ]
    if split.weekday_kwh is not None:
        facts.append(
            Fact(
                "📅",
                "Jour ouvré moyen",
                f"{number(split.weekday_kwh * factor, 0)} kg CO2e par jour.",
            )
        )
    if split.weekend_kwh is not None:
        facts.append(
            Fact(
                "🌙",
                "Jour de week-end moyen",
                f"{number(split.weekend_kwh * factor, 0)} kg CO2e par jour.",
            )
        )
    facts.append(
        Fact(
            "ℹ️",
            "Méthode",
            "Énergie mesurée x facteur d'émission saisi. Estimation : le facteur "
            "réel dépend du fournisseur et de l'heure.",
        )
    )
    components.facts(facts)
