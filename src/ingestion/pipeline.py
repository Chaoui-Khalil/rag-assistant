
import uuid
from pathlib import Path
import hashlib

from src.ingestion.pdf_loader import extract_text_from_pdf
from src.preprocessing.chunker import create_chunks
from src.embeddings.embedder import generate_embeddings
from src.retrieval.vector_store import (
    add_documents,
    get_collection_count,
    get_document_by_hash
)


def calculate_file_hash(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(4096), b""):
            sha256.update(block)

    return sha256.hexdigest()


def ingest_pdf(
    pdf_path,
    chunk_size=500,
    overlap=50,
    collection_name="machine_learning_yearning"
):
    pdf_path = Path(pdf_path)

    # 1. Vérifier le fichier
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Le fichier PDF est introuvable : {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Le fichier fourni doit être un PDF.")

    # 2. Calculer l'empreinte du fichier
    file_hash = calculate_file_hash(pdf_path)

    # 3. Vérifier si le PDF existe déjà dans cette collection
    existing_document = get_document_by_hash(
        file_hash,
        collection_name=collection_name
    )

    if existing_document:
        print(f"Document déjà indexé : {pdf_path.name}")

        return {
            "document_id": existing_document["document_id"],
            "source_name": existing_document["source_name"],
            "status": "already_indexed",
            "chunks": 0,
            "stored": 0,
            "collection_count": get_collection_count(collection_name)
        }

    # 4. Extraire le texte
    document_id = uuid.uuid4().hex
    pages = extract_text_from_pdf(pdf_path)

    if not pages:
        raise ValueError(
            f"Aucun texte exploitable dans le PDF : {pdf_path.name}"
        )

    # 5. Créer les chunks
    chunks = create_chunks(
        pages,
        chunk_size=chunk_size,
        overlap=overlap
    )

    # 6. Générer les embeddings
    texts = [chunk["text"] for chunk in chunks]
    embeddings = generate_embeddings(texts)

    # 7. Enregistrer dans la collection de la session
    stored_count = add_documents(
        chunks,
        embeddings,
        document_id,
        pdf_path.name,
        file_hash,
        collection_name=collection_name
    )

    return {
        "document_id": document_id,
        "source_name": pdf_path.name,
        "status": "indexed",
        "pages": len(pages),
        "chunks": len(chunks),
        "stored": stored_count,
        "collection_count": get_collection_count(collection_name)
    }


def ingest_pdfs(
    pdf_paths,
    chunk_size=500,
    overlap=50,
    collection_name="machine_learning_yearning"
):
    results = []

    for pdf_path in pdf_paths:
        print(f"\n--- Ingestion de {Path(pdf_path).name} ---")

        result = ingest_pdf(
            pdf_path,
            chunk_size=chunk_size,
            overlap=overlap,
            collection_name=collection_name
        )

        results.append(result)

    return results


if __name__ == "__main__":
    pdf_path = Path("data/raw/machine-learning-yearning.pdf")

    results = ingest_pdf(pdf_path)

    print("\n--- Résultats de l'ingestion ---")
    print("ID du document :", results["document_id"])
    print("Nom du document :", results["source_name"])
    print("Pages extraites :", results["pages"])
    print("Chunks générés :", results["chunks"])
    print("Chunks stockés :", results["stored"])
    print("Total dans ChromaDB :", results["collection_count"])
