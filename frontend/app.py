"""Tableau de bord Streamlit de SteelWatt : menu, données et état de l'API.

Lancement (depuis le dossier frontend, pour appliquer le thème) ::

    cd frontend
    streamlit run app.py

L'adresse de l'API est lue dans la variable d'environnement ``API_URL``
(par défaut ``http://localhost:8000``).
"""

from __future__ import annotations

import streamlit as st

import services
from api_client import api_url
from ui import api_badge, sidebar_data_source

st.set_page_config(page_title="SteelWatt · Énergie", page_icon="⚡", layout="wide")

pages = {
    "Tableau de bord": [
        st.Page(
            "views/accueil.py", title="Accueil", icon=":material/home:", default=True
        ),
    ],
    "Version 1 (en cours de remplacement)": [
        st.Page(
            "views/prevision.py", title="Prévision (v1)", icon=":material/timeline:"
        ),
        st.Page("views/journee.py", title="Journée (v1)", icon=":material/show_chart:"),
        st.Page("views/etat.py", title="État (v1)", icon=":material/monitor_heart:"),
    ],
}

with st.sidebar:
    st.markdown("### ⚡ SteelWatt")
    st.caption("Tableau de bord énergie · aciérie")
    sidebar_data_source()
    st.divider()
    if st.button("Actualiser", icon=":material/refresh:", width="stretch"):
        services.clear()  # avant tout appel : la page relit l'API
    api_badge(services.call("health"))
    st.caption(f"API : {api_url()}")

st.navigation(pages).run()
