
import chromadb
from pathlib import Path

# Dossier de stockage ChromaDB
VECTORSTORE_PATH = Path("vectorstore")

client = chromadb.PersistentClient(
    path=str(VECTORSTORE_PATH)
)

# Collection par défaut pour les tests locaux
COLLECTION_NAME = "machine_learning_yearning"


def get_collection(collection_name=COLLECTION_NAME):
    """Récupère ou crée une collection ChromaDB."""
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"description": "Documents indexed by the RAG system"}
    )


# Collection par défaut pour conserver la compatibilité
collection = get_collection()


def reset_collection(collection_name=COLLECTION_NAME):
    """Réinitialise une collection."""
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    return get_collection(collection_name)


def add_documents(
    chunks, embeddings, document_id, source_name, file_hash,
    collection_name=COLLECTION_NAME
):
    """Enregistre les chunks et leurs embeddings."""

    current_collection = get_collection(collection_name)

    ids = [
        f"{document_id}_chunk_{i:03d}"
        for i in range(len(chunks))
    ]

    documents = [chunk["text"] for chunk in chunks]

    metadatas = [
        {
            "document_id": document_id,
            "source_name": source_name,
            "file_hash": file_hash,
            "page_start": chunk["page_start"],
            "page_end": chunk["page_end"]
        }
        for chunk in chunks
    ]

    current_collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    return len(ids)


def delete_document(document_id, collection_name=COLLECTION_NAME):
    current_collection = get_collection(collection_name)
    current_collection.delete(where={"document_id": document_id})


def get_collection_count(collection_name=COLLECTION_NAME):
    return get_collection(collection_name).count()


def get_documents(collection_name=COLLECTION_NAME):
    current_collection = get_collection(collection_name)

    results = current_collection.get(include=["metadatas"])
    documents = {}

    for metadata in results["metadatas"]:
        document_id = metadata["document_id"]

        if document_id not in documents:
            documents[document_id] = {
                "document_id": document_id,
                "source_name": metadata["source_name"],
                "chunks": 0
            }

        documents[document_id]["chunks"] += 1

    return list(documents.values())


def document_exists(document_id, collection_name=COLLECTION_NAME):
    current_collection = get_collection(collection_name)

    results = current_collection.get(
        where={"document_id": document_id},
        include=["metadatas"]
    )

    return len(results["ids"]) > 0


def get_document_by_hash(file_hash, collection_name=COLLECTION_NAME):
    current_collection = get_collection(collection_name)

    results = current_collection.get(
        where={"file_hash": file_hash},
        include=["metadatas"]
    )

    if not results["ids"]:
        return None

    metadata = results["metadatas"][0]

    return {
        "document_id": metadata["document_id"],
        "source_name": metadata["source_name"],
        "file_hash": metadata["file_hash"]
    }


def update_document_hash(
    document_id, file_hash, collection_name=COLLECTION_NAME
):
    current_collection = get_collection(collection_name)

    results = current_collection.get(
        where={"document_id": document_id},
        include=["metadatas"]
    )

    if not results["ids"]:
        return 0

    updated_metadatas = []

    for metadata in results["metadatas"]:
        metadata["file_hash"] = file_hash
        updated_metadatas.append(metadata)

    current_collection.update(
        ids=results["ids"],
        metadatas=updated_metadatas
    )

    return len(results["ids"])
