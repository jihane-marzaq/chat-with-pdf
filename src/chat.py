
from pathlib import Path

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate


BASE_DIR = Path(__file__).resolve().parents[1]

CHROMA_DIR = BASE_DIR / "chroma_db"


# 1. Initialiser les embeddings
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# 2. Charger la base vectorielle
vector_store = Chroma(
    collection_name="pdf_collection",
    persist_directory=str(CHROMA_DIR),
    embedding_function=embeddings
)


# 3. Initialiser le modèle LLM
llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)


# 4. Définir le prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Tu es un assistant spécialisé dans l'analyse de documents.

        Réponds à la question uniquement à partir du contexte fourni.

        Règles :
        - N'invente aucune information.
        - Si le contexte ne contient pas la réponse,
          indique clairement que tu ne trouves pas
          cette information dans les documents.
        - Réponds en français.
        - Donne une réponse claire et structurée.
        - Ne présente pas une supposition comme un fait.

        CONTEXTE :
        {context}
        """
    ),
    (
        "human",
        "{question}"
    )
])


# 5. Fonction de recherche et de génération
def ask_question(question):

    # Recherche des passages pertinents
    results = vector_store.similarity_search(
        question,
        k=4
    )

    if not results:
        return "Aucun passage pertinent trouvé.", []

    # Construire le contexte
    context_parts = []

    for document in results:

        source = document.metadata.get("source", "Inconnue")

        page = document.metadata.get("page", "?")

        context_parts.append(
            f"[Source : {source}, page : {page}]\n"
            f"{document.page_content}"
        )

    context = "\n\n".join(context_parts)

    # Construire le prompt
    messages = prompt.invoke({
        "context": context,
        "question": question
    })

    # Générer la réponse
    response = llm.invoke(messages)

    return response.content, results


# 6. Interface en ligne de commande
if __name__ == "__main__":

    print("=== CHAT WITH PDF ===")
    print("Tape 'exit' pour quitter.")

    while True:

        question = input("\nVotre question : ")

        if question.lower() == "exit":
            break

        answer, sources = ask_question(question)

        print("\n=== REPONSE ===")
        print(answer)

        print("\n=== SOURCES ===")

        for document in sources:

            print(
                f"- {document.metadata.get('source')}, "
                f"page {document.metadata.get('page')}"
            )
