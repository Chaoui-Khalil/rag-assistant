
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Chargement du modèle sur : {DEVICE}")

model = SentenceTransformer(MODEL_NAME, device=DEVICE)

def generate_embeddings(texts):
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    return embeddings
