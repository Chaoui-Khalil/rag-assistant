
from pathlib import Path
import pymupdf

from src.preprocessing.text_cleaner import clean_text


def extract_text_from_pdf(pdf_path):
    """
    Extrait et nettoie le texte d'un PDF page par page.
    Ignore les pages vides.
    """

    pages = []

    document = pymupdf.open(pdf_path)

    for page_number, page in enumerate(document, start=1):

        # Extraction du texte
        text = page.get_text("text")

        # Nettoyage du texte
        text = clean_text(text)

        # Ignorer les pages vides
        if not text:
            continue

        pages.append({
            "page": page_number,
            "text": text
        })

    document.close()

    return pages


if __name__ == "__main__":

    pdf_path = Path("data/raw/machine-learning-yearning.pdf")

    pages = extract_text_from_pdf(pdf_path)

    print("Nombre de pages contenant du texte :", len(pages))

    print("\n--- Première page contenant du texte ---\n")
    print(pages[0]["text"][:1500])
