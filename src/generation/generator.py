
from src.retrieval.retriever import retrieve
from src.generation.gemini_client import generate_response


def build_context(retrieved_results):
    """Transforme les chunks récupérés en contexte textuel."""

    context_parts = []

    documents = retrieved_results["documents"][0]
    metadatas = retrieved_results["metadatas"][0]

    for i in range(len(documents)):
        metadata = metadatas[i]

        context_part = f"""
Source : {metadata["source_name"]}
Pages : {metadata["page_start"]} à {metadata["page_end"]}

Contenu :
{documents[i]}
"""
        context_parts.append(context_part)

    return "\n\n".join(context_parts)


def build_prompt(question, context):
    """Construit le prompt envoyé à Gemini."""

    return f"""
Tu es un assistant intelligent qui répond aux questions
en utilisant les documents fournis comme source principale.

Règles :
1. Utilise uniquement les informations présentes dans le CONTEXTE.
2. N'invente aucune information.
3. Si le contexte ne contient pas la réponse,
   indique clairement que l'information n'est pas disponible
   dans les documents fournis.
4. Réponds de manière claire, précise et structurée.
5. Réponds dans la même langue que la question.

CONTEXTE :

{context}

QUESTION :

{question}

RÉPONSE :
"""


def answer_question(
    question,
    top_k=3,
    document_ids=None,
    collection_name="machine_learning_yearning"
):
    """Exécute le pipeline RAG dans la collection indiquée."""

    # 1. Recherche dans la collection de l'utilisateur
    results = retrieve(
        question,
        top_k=top_k,
        document_ids=document_ids,
        collection_name=collection_name
    )

    # 2. Vérifier si des passages pertinents existent
    if not results["documents"][0]:
        return {
            "answer": (
                "Je n'ai trouvé aucun passage suffisamment pertinent "
                "dans les documents fournis pour répondre à cette question."
            ),
            "sources": []
        }

    # 3. Construire le contexte et le prompt
    context = build_context(results)
    prompt = build_prompt(question, context)

    # 4. Générer la réponse avec Gemini
    answer = generate_response(prompt)

    # 5. Récupérer les sources
    sources = []

    for metadata in results["metadatas"][0]:
        source = {
            "document": metadata["source_name"],
            "page_start": metadata["page_start"],
            "page_end": metadata["page_end"]
        }

        if source not in sources:
            sources.append(source)

    return {
        "answer": answer,
        "sources": sources
    }
