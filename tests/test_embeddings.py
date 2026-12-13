
import torch

from src.embeddings.embedder import generate_embeddings


# Trois phrases de test
texts = [
    "Machine learning is a branch of artificial intelligence.",
    "Deep learning uses neural networks.",
    "The weather is sunny today."
]


# Générer les embeddings
embeddings = generate_embeddings(texts)


# Afficher les résultats
print("\n--- Résultats ---")

print("Dimensions :", embeddings.shape)
print("Type :", type(embeddings))
print("Device utilisé par le modèle :", "CUDA" if torch.cuda.is_available() else "CPU")

print("\nPremier embedding :")
print(embeddings[0][:10])


# Vérifier la mémoire GPU
print("\nMémoire GPU utilisée :")
print(round(torch.cuda.memory_allocated() / (1024 ** 3), 3), "GB")
