
import os
from dotenv import load_dotenv

# Charger les variables du fichier .env
load_dotenv()

# Configuration Gemini
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Modèle Gemini utilisé pour la génération
GEMINI_MODEL = "gemini-3.5-flash-lite"
