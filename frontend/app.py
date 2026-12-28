"""Front Streamlit de SteelWatt : point d'entrée et menu des pages.

Lancement ::

    streamlit run frontend/app.py

L'adresse de l'API est lue dans la variable d'environnement ``API_URL``
(par défaut ``http://localhost:8000``).
"""

from __future__ import annotations

import streamlit as st

from api_client import api_url

st.set_page_config(page_title="SteelWatt", page_icon="⚡", layout="wide")

pages = [
    st.Page("views/prevision.py", title="Prévision", icon="🔮", default=True),
    st.Page("views/journee.py", title="Journée", icon="📈"),
    st.Page("views/etat.py", title="État", icon="🩺"),
]

with st.sidebar:
    st.markdown("**SteelWatt** : prévision à 1 h de la consommation d'une aciérie.")
    st.caption(f"API : {api_url()}")

st.navigation(pages).run()
