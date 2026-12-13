
from src.embeddings.embedder import generate_embeddings
from src.retrieval.vector_store import collection


def retrieve(query, top_k=5, document_ids=None):
    """
    Recherche les chunks les plus pertinents
    dans les documents indexés.
    """

    # 1. Transformer la question en embedding
    query_embedding = generate_embeddings([query])

    # 2. Préparer les paramètres de recherche
    search_params = {
        "query_embeddings": query_embedding.tolist(),
        "n_results": top_k
    }

    # 3. Filtrer par documents si nécessaire
    if document_ids is not None:

        if not document_ids:
            raise ValueError("La liste des documents ne doit pas être vide.")

        search_params["where"] = {
            "document_id": {
                "$in": document_ids
            }
        }

    # 4. Rechercher dans ChromaDB
    results = collection.query(
        **search_params,
        include=["documents", "metadatas", "distances"]
    )


    # Seuil expérimental à valider
    DISTANCE_THRESHOLD = 26.0

    filtered_results = [
        (doc, metadata, distance)
        for doc, metadata, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        )
        if distance <= DISTANCE_THRESHOLD
    ]

    return {
        "documents": [[item[0] for item in filtered_results]],
        "metadatas": [[item[1] for item in filtered_results]],
        "distances": [[item[2] for item in filtered_results]]
    }



if __name__ == "__main__":

    questions = [
        "What is supervised learning?",
        "What is the name of the student?",
        "What is the capital of Japan?"
    ]

    for question in questions:

        print("\n" + "=" * 60)
        print("QUESTION :", question)
        print("=" * 60)

        results = retrieve(question, top_k=5)

        for i, (document, metadata, distance) in enumerate(
            zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            ),
            start=1
        ):

            print(f"\n--- Résultat {i} ---")
            print("Document :", metadata["source_name"])
            print(
                "Pages :",
                metadata["page_start"],
                "à",
                metadata["page_end"]
            )
            print("Distance :", round(distance, 4))
            print("Texte :", document[:300])
