
from pathlib import Path

from src.ingestion.pdf_loader import extract_text_from_pdf
from src.preprocessing.chunker import create_chunks


# 1. Charger et extraire le texte du PDF
pdf_path = Path("data/raw/machine-learning-yearning.pdf")

pages = extract_text_from_pdf(pdf_path)

print("Nombre de pages :", len(pages))


# 2. Découper le texte en chunks
chunks = create_chunks(
    pages,
    chunk_size=500,
    overlap=50
)

print("Nombre total de chunks :", len(chunks))


# 3. Afficher quelques statistiques
total_words = sum(
    len(chunk["text"].split()) for chunk in chunks
)

print("Nombre total de mots dans les chunks :", total_words)


# 4. Afficher les trois premiers chunks
for i, chunk in enumerate(chunks[:3]):

    print(f"\n--- Chunk {i+1} ---")
    print("Pages :", chunk["page_start"], "à", chunk["page_end"])
    print("Nombre de mots :", len(chunk["text"].split()))
    print("Aperçu :", chunk["text"][:300])
