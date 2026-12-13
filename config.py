
import os
import streamlit as st
from dotenv import load_dotenv

# Charger les variables du fichier .env en local
load_dotenv()

# Récupérer la clé depuis les Secrets Streamlit en production
try:
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
except (KeyError, FileNotFoundError):
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Modèle Gemini
GEMINI_MODEL = "gemini-3.5-flash-lite"

if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY introuvable. "
        "Configurez-la dans .env ou dans les Secrets Streamlit."
    )
