"""Tableau de bord Streamlit de SteelWatt : menu, données et état du service.

Lancement (depuis le dossier frontend, pour appliquer le thème) ::

    cd frontend
    streamlit run app.py

L'adresse du service de prévision est lue dans la variable d'environnement
``API_URL`` (par défaut ``http://localhost:8000``).
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

import components
import services
import style
from ui import sidebar_data_source

ASSETS = Path(__file__).parent / "assets"

st.set_page_config(
    page_title="SteelWatt · Énergie",
    page_icon=str(ASSETS / "icon.svg"),
    layout="wide",
    initial_sidebar_state="expanded",
)
st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "icon.svg"), size="large")
style.inject()

pages = {
    "Tableau de bord": [
        st.Page(
            "views/accueil.py",
            title="Accueil",
            icon=":material/dashboard:",
            default=True,
        ),
        st.Page("views/prevision.py", title="Prévision", icon=":material/speed:"),
        st.Page("views/journee.py", title="Journée", icon=":material/calendar_today:"),
        st.Page("views/analyse.py", title="Analyse", icon=":material/grid_on:"),
        st.Page("views/cout.py", title="Coût et CO2", icon=":material/euro:"),
    ],
    "Ancienne version": [
        st.Page("views/etat.py", title="État (v1)", icon=":material/monitor_heart:"),
    ],
}

with st.sidebar:
    sidebar_data_source()
    if st.button("Actualiser", icon=":material/refresh:", width="stretch"):
        services.clear()  # avant tout appel : la page relit le service
    state = services.service_state()
    st.markdown(
        components.service_pill(state.online, state.horizon), unsafe_allow_html=True
    )

st.navigation(pages).run()
