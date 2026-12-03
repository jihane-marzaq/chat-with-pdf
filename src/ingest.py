
from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


# 1. Définir les chemins du projet
BASE_DIR = Path(__file__).resolve().parents[1]

PDF_DIR = BASE_DIR / "data" / "pdfs"
CHROMA_DIR = BASE_DIR / "chroma_db"


# 2. Initialiser le modèle d'embeddings
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# 3. Charger les PDF
def load_pdfs():

    documents = []

    pdf_files = list(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"Aucun PDF trouvé dans {PDF_DIR}"
        )

    for pdf_path in pdf_files:

        print(f"Lecture du fichier : {pdf_path.name}")

        reader = PdfReader(str(pdf_path))

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text() or ""

            if text.strip():

                document = Document(
                    page_content=text,
                    metadata={
                        "source": pdf_path.name,
                        "page": page_number
                    }
                )

                documents.append(document)

    return documents


# 4. Découper les documents en chunks
def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    return chunks


# 5. Enregistrer les chunks dans ChromaDB
def create_vector_database(chunks):

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="pdf_collection",
        persist_directory=str(CHROMA_DIR)
    )

    return vector_store


# 6. Exécuter le pipeline d'indexation
if __name__ == "__main__":

    print("\n--- ETAPE 1 : CHARGEMENT DES PDF ---")

    documents = load_pdfs()

    print("Nombre de pages chargées :", len(documents))

    print("\n--- ETAPE 2 : CHUNKING ---")

    chunks = split_documents(documents)

    print("Nombre de chunks :", len(chunks))

    print("\n--- ETAPE 3 : VECTORISATION ET STOCKAGE ---")

    vector_store = create_vector_database(chunks)

    print("\nIndexation terminée avec succès !")

    print("Base vectorielle :", CHROMA_DIR)
