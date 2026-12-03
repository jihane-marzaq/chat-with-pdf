
from pathlib import Path

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


BASE_DIR = Path(__file__).resolve().parents[1]

CHROMA_DIR = BASE_DIR / "chroma_db"


# 1. Reconnecter les embeddings
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# 2. Recharger la base vectorielle
vector_store = Chroma(
    collection_name="pdf_collection",
    persist_directory=str(CHROMA_DIR),
    embedding_function=embeddings
)


# 3. Poser une question
query = input("Pose ta question : ")


# 4. Rechercher les 4 chunks les plus pertinents
results = vector_store.similarity_search_with_score(
    query,
    k=4
)


# 5. Afficher les résultats
print("\n--- RESULTATS DE LA RECHERCHE ---")

for i, (document, score) in enumerate(results, start=1):

    print(f"\nRésultat {i}")

    print("Source :", document.metadata.get("source"))

    print("Page :", document.metadata.get("page"))

    print("Distance :", score)

    print("Contenu :")

    print(document.page_content)
