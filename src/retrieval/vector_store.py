
import chromadb
from pathlib import Path


# Dossier où ChromaDB conserve les données
VECTORSTORE_PATH = Path("vectorstore")

client = chromadb.PersistentClient(
    path=str(VECTORSTORE_PATH)
)

COLLECTION_NAME = "machine_learning_yearning"

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"description": "Documents indexed by the RAG system"}
)


def reset_collection():
    """
    Supprime l'ancienne collection et la recrée.
    Utile lorsqu'on change de modèle d'embeddings.
    """
    global collection

    client.delete_collection(name=COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "Documents indexed by the RAG system"}
    )

    print("Collection ChromaDB réinitialisée avec succès.")


def add_documents(chunks, embeddings, document_id, source_name, file_hash):
    """
    Stocke les chunks d'un document avec leurs embeddings
    et leurs métadonnées.
    """

    ids = [
        f"{document_id}_chunk_{i:03d}"
        for i in range(len(chunks))
    ]

    documents = [
        chunk["text"]
        for chunk in chunks
    ]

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

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    return len(ids)



def delete_document(document_id):
    """
    Supprime tous les chunks appartenant à un document.
    """

    collection.delete(
        where={"document_id": document_id}
    )


def get_collection_count():
    """
    Retourne le nombre total de chunks stockés.
    """

    return collection.count()



def get_documents():
    """
    Retourne la liste des documents enregistrés dans ChromaDB.
    Chaque document apparaît une seule fois.
    """

    results = collection.get(
        include=["metadatas"]
    )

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



def document_exists(document_id):
    """
    Vérifie si un document existe dans ChromaDB.
    """

    results = collection.get(
        where={"document_id": document_id},
        include=["metadatas"]
    )

    return len(results["ids"]) > 0



def get_document_by_hash(file_hash):
    """
    Recherche un document à partir de son empreinte SHA-256.

    Retourne les informations du document s'il existe,
    sinon retourne None.
    """

    results = collection.get(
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




def update_document_hash(document_id, file_hash):
    """
    Ajoute ou met à jour le hash SHA-256
    dans les métadonnées de tous les chunks d'un document.
    """

    results = collection.get(
        where={"document_id": document_id},
        include=["metadatas"]
    )

    if not results["ids"]:
        return 0

    updated_metadatas = []

    for metadata in results["metadatas"]:
        metadata["file_hash"] = file_hash
        updated_metadatas.append(metadata)

    collection.update(
        ids=results["ids"],
        metadatas=updated_metadatas
    )

    return len(results["ids"])
