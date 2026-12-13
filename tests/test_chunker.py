
from src.preprocessing.chunker import create_chunks

# Créer deux pages simulées
pages = [
    {
        "page": 1,
        "text": " ".join([f"mot{i}" for i in range(300)])
    },
    {
        "page": 2,
        "text": " ".join([f"mot{i}" for i in range(300, 700)])
    }
]

# Appliquer le chunking
chunks = create_chunks(
    pages,
    chunk_size=500,
    overlap=50
)

print("Nombre de chunks :", len(chunks))

# Afficher les informations de chaque chunk
for i, chunk in enumerate(chunks):

    word_count = len(chunk["text"].split())

    print(
        f"Chunk {i+1}: {word_count} mots | "
        f"Pages {chunk['page_start']} à {chunk['page_end']}"
    )
