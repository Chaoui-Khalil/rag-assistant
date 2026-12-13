
from sentence_transformers import SentenceTransformer


# Nom du modèle d'embeddings
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


# Charger le modèle sur le GPU
model = SentenceTransformer(
    MODEL_NAME,
    device="cuda"
)



def generate_embeddings(texts):
    """
    Transforme une liste de textes en vecteurs numériques (embeddings).

    Args:
        texts: liste de textes à transformer.

    Returns:
        Matrice d'embeddings.
    """

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    return embeddings
