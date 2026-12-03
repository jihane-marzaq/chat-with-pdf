from langchain_ollama import ChatOllama, OllamaEmbeddings

# 1. Initialiser le LLM
llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)

# 2. Envoyer une question au LLM
response = llm.invoke(
    "Explique le RAG en trois phrases."
)

print("REPONSE DU LLM :")
print(response.content)


# 3. Initialiser le modèle d'embeddings
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# 4. Transformer un texte en vecteur
vector = embeddings.embed_query(
    "Le RAG combine recherche et génération."
)

print("\nEMBEDDING :")
print("Nombre de dimensions :", len(vector))
print("Premières valeurs :", vector[:5])