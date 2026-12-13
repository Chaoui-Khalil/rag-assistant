
from pathlib import Path

from src.ingestion.pdf_loader import extract_text_from_pdf
from src.preprocessing.chunker import create_chunks
from src.embeddings.embedder import generate_embeddings


# 1. Charger le PDF et extraire son texte
pdf_path = Path("data/raw/machine-learning-yearning.pdf")

pages = extract_text_from_pdf(pdf_path)


# 2. Découper le texte en chunks
chunks = create_chunks(
    pages,
    chunk_size=500,
    overlap=50
)


# 3. Récupérer uniquement le texte des chunks
texts = [chunk["text"] for chunk in chunks]


# 4. Générer les embeddings sur le GPU
embeddings = generate_embeddings(texts)


# 5. Afficher les résultats
print("\n--- Résultats des embeddings du PDF ---")

print("Nombre de pages :", len(pages))
print("Nombre de chunks :", len(chunks))
print("Dimensions des embeddings :", embeddings.shape)

print("\nPremier chunk :")
print(texts[0][:200])

print("\nPremier embedding :")
print(embeddings[0][:10])
