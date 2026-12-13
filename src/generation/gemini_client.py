
from google import genai

from config import GEMINI_API_KEY, GEMINI_MODEL


# Vérifier que la clé API existe
if not GEMINI_API_KEY:
    raise ValueError(
        "La clé GEMINI_API_KEY est introuvable dans le fichier .env"
    )


# Créer le client Gemini
client = genai.Client(
    api_key=GEMINI_API_KEY
)


def generate_response(prompt):
    """
    Envoie un prompt à Gemini et retourne sa réponse.
    """

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    return response.text
