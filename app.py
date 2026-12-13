
import streamlit as st
from pathlib import Path

from src.ingestion.pipeline import ingest_pdf
from src.retrieval.vector_store import get_documents
from src.generation.generator import answer_question


# Configuration de la page
st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 PDF RAG Assistant")
st.caption("Posez vos questions à partir de vos documents PDF.")


# -----------------------------------
# 1. Importation des documents
# -----------------------------------

st.header("1. Importer des documents")

uploaded_files = st.file_uploader(
    "Sélectionnez vos fichiers PDF",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Importer les documents", disabled=not uploaded_files):

    data_directory = Path("data/raw")
    data_directory.mkdir(parents=True, exist_ok=True)

    for uploaded_file in uploaded_files:

        pdf_path = data_directory / uploaded_file.name
        pdf_path.write_bytes(uploaded_file.getbuffer())

        try:
            result = ingest_pdf(str(pdf_path))
            st.success(f"Traitement terminé : {uploaded_file.name}")
        except Exception as e:
            st.error(f"Erreur avec {uploaded_file.name} : {e}")

    st.rerun()


# -----------------------------------
# 2. Affichage des documents
# -----------------------------------

st.divider()
st.header("2. Documents disponibles")

documents = get_documents()

if not documents:
    st.info("Aucun document indexé. Importez d'abord un PDF.")
else:
    for document in documents:
        st.write(
            f"📄 **{document['source_name']}** "
            f"({document['chunks']} chunks)"
        )


# -----------------------------------
# 3. Questions / Réponses
# -----------------------------------

st.divider()
st.header("3. Poser une question")

if documents:

    use_all_documents = st.checkbox(
        "Rechercher dans tous les documents",
        value=True
    )

    selected_documents = []

    if not use_all_documents:

        selected_documents = st.multiselect(
            "Sélectionnez les documents à utiliser",
            options=documents,
            format_func=lambda d: d["source_name"]
        )

    question = st.text_area(
        "Votre question",
        placeholder="Exemple : What is supervised learning?"
    )

    if st.button("Envoyer la question"):

        if not question.strip():
            st.warning("Veuillez saisir une question.")

        elif not use_all_documents and not selected_documents:
            st.warning("Veuillez sélectionner au moins un document.")

        else:

            document_ids = None

            if not use_all_documents:
                document_ids = [
                    document["document_id"]
                    for document in selected_documents
                ]

            with st.spinner("Recherche et génération de la réponse..."):

                try:
                    result = answer_question(
                        question,
                        top_k=5,
                        document_ids=document_ids
                    )

                    st.subheader("Réponse")
                    st.write(result["answer"])

                    st.subheader("Sources")

                    if result["sources"]:

                        for source in result["sources"]:
                            st.write(
                                f"📄 **{source['document']}** — "
                                f"Pages {source['page_start']} "
                                f"à {source['page_end']}"
                            )

                    else:
                        st.info("Aucune source pertinente trouvée.")

                except Exception as e:
                    st.error(f"Une erreur est survenue : {e}")
