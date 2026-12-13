from src.retrieval.retriever import retrieve
from src.generation.gemini_client import generate_response


def build_context(retrieved_results):
    """
    Transforme les chunks récupérés en un contexte textuel
    qui sera envoyé au LLM.
    """

    context_parts = []

    documents = retrieved_results["documents"][0]
    metadatas = retrieved_results["metadatas"][0]

    for i in range(len(documents)):

        metadata = metadatas[i]

        source_name = metadata["source_name"]
        page_start = metadata["page_start"]
        page_end = metadata["page_end"]

        chunk_text = documents[i]

        context_part = f"""
Source : {source_name}
Pages : {page_start} à {page_end}

Contenu :
{chunk_text}
"""

        context_parts.append(context_part)

    return "\n\n".join(context_parts)




def build_prompt(question, context):
    """
    Construit le prompt envoyé à Gemini
    en combinant la question et le contexte documentaire.
    """

    prompt = f"""
Tu es un assistant intelligent qui répond aux questions
en utilisant les documents fournis comme source principale.

Voici les règles à respecter :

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

    return prompt



def answer_question(question, top_k=3, document_ids=None):
    """
    Exécute le pipeline RAG complet :
    recherche, construction du contexte et génération de la réponse.
    """

    # 1. Rechercher les chunks pertinents
    results = retrieve(
        question,
        top_k=top_k,
        document_ids=document_ids
    )

    # Vérifier si des passages pertinents ont été trouvés
    if not results["documents"][0]:
        return {
            "answer": "Je n'ai trouvé aucun passage suffisamment pertinent dans les documents fournis pour répondre à cette question.",
            "sources": []
        }

    # 2. Construire le contexte
    context = build_context(results)

    # 3. Construire le prompt
    prompt = build_prompt(question, context)

    # 4. Générer la réponse avec Gemini
    answer = generate_response(prompt)

    # 5. Récupérer les sources utilisées
    sources = []
    metadatas = results["metadatas"][0]

    for metadata in metadatas:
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