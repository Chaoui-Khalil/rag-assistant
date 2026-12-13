
def create_chunks(pages, chunk_size=500, overlap=50):
    """
    Découpe les pages d'un PDF en chunks.
    Chaque chunk conserve ses numéros de pages d'origine.

    Args:
        pages: liste de dictionnaires contenant page et text.
        chunk_size: nombre maximal de mots par chunk.
        overlap: nombre de mots communs entre deux chunks.

    Returns:
        Liste de chunks avec leur contenu et leurs pages sources.
    """

    chunks = []

    # Regrouper le texte des pages en conservant leur provenance
    words = []

    for page in pages:
        page_words = page["text"].split()

        for word in page_words:
            words.append({
                "word": word,
                "page": page["page"]
            })

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        end = start + chunk_size
        chunk_words = words[start:end]

        if not chunk_words:
            continue

        # Extraire le texte du chunk
        chunk_text = " ".join(
            item["word"] for item in chunk_words
        )

        # Récupérer les pages d'origine
        page_numbers = [
            item["page"] for item in chunk_words
        ]

        chunks.append({
            "text": chunk_text,
            "page_start": min(page_numbers),
            "page_end": max(page_numbers)
        })

    return chunks
