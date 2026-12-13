
import re


def clean_text(text):
    """
    Nettoie le texte extrait d'un PDF.

    - Supprime les espaces inutiles.
    - Remplace les retours à la ligne multiples.
    - Supprime les espaces au début et à la fin.
    """

    # Remplacer les retours à la ligne par des espaces
    text = text.replace("\n", " ")

    # Réduire les espaces multiples à un seul espace
    text = re.sub(r"\s+", " ", text)

    # Supprimer les espaces au début et à la fin
    text = text.strip()

    return text
