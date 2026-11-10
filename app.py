"""Streamlit interface for MedLit RAG."""

from __future__ import annotations

import hashlib
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
import streamlit as st

from rag_pipeline import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_VECTOR_STORE_DIR,
    EmbeddingManager,
    RAGRetriever,
    VectorStore,
    index_uploaded_pdf,
    rag_answer,
)


load_dotenv()

APP_NAME = "MedLit RAG"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] { background: #0f1117; }
    [data-testid="stSidebar"] {
        background: #161b27;
        border-right: 1px solid #2a2f3e;
    }
    .medlit-header {
        background: linear-gradient(135deg, #172554 0%, #123c65 58%, #0c2d4d 100%);
        border: 1px solid #2563eb55;
        border-radius: 16px;
        padding: 28px 34px;
        margin-bottom: 22px;
    }
    .medlit-header h1 { color: #e2e8f0; margin: 0 0 8px 0; font-size: 2rem; }
    .medlit-header p { color: #bfdbfe; margin: 0; font-size: .96rem; }
    [data-testid="stFileUploader"] > div {
        background: #161b27 !important;
        border: 1px dashed #365477 !important;
        border-radius: 12px !important;
    }
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_embedding_manager() -> EmbeddingManager:
    manager = EmbeddingManager(
        model_name=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    )
    manager.load()
    return manager


@st.cache_resource(show_spinner=False)
def get_vector_store() -> VectorStore:
    return VectorStore(
        persist_dir=os.getenv("VECTOR_STORE_DIR", DEFAULT_VECTOR_STORE_DIR)
    )


def get_api_key() -> str:
    """Read the Groq key from Streamlit secrets or the environment."""
    try:
        secret_value = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret_value = ""
    return secret_value or os.getenv("GROQ_API_KEY", "")


def get_llm(api_key: str) -> ChatGroq:
    model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    return ChatGroq(
        groq_api_key=api_key,
        model=model,
        temperature=0.1,
        max_tokens=2048,
    )


for key, default in (
    ("chat_history", []),
    ("last_result", None),
):
    if key not in st.session_state:
        st.session_state[key] = default


# ---------------------------------------------------------------------------
# Sidebar: configuration, uploads, and retrieval settings
# ---------------------------------------------------------------------------

api_key = get_api_key()
with st.sidebar:
    st.markdown(f"## 🧬 {APP_NAME}")
    st.caption("Biomedical literature exploration")
    st.divider()

    st.markdown("### Upload research papers")
    uploaded_files = st.file_uploader(
        "Choose one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Text-based biomedical research PDFs are supported. Scanned PDFs require OCR first.",
    )

    vector_store = get_vector_store()
    if uploaded_files:
        known_hashes = vector_store.indexed_file_hashes()
        for uploaded_file in uploaded_files:
            pdf_bytes = uploaded_file.getvalue()
            file_hash = hashlib.sha256(pdf_bytes).hexdigest()
            if file_hash in known_hashes:
                st.info(f"Already indexed: {uploaded_file.name}")
                continue

            status = st.empty()
            try:
                with st.spinner(f"Indexing {uploaded_file.name}…"):
                    result = index_uploaded_pdf(
                        pdf_bytes=pdf_bytes,
                        filename=uploaded_file.name,
                        vector_store=vector_store,
                        embedding_manager=get_embedding_manager(),
                        status_callback=status.caption,
                    )
                known_hashes.add(file_hash)
                status.empty()
                st.success(
                    f"Indexed {uploaded_file.name}: "
                    f"{result['pages']} pages, {result['chunks']} chunks."
                )
            except Exception as exc:
                status.empty()
                st.error(f"Could not index {uploaded_file.name}: {exc}")

    indexed_files = sorted(vector_store.indexed_files())
    if indexed_files:
        st.divider()
        st.markdown(f"### Indexed papers ({len(indexed_files)})")
        for filename in indexed_files:
            st.caption(f"📄 {filename}")

        if st.button("Clear all indexed papers", use_container_width=True):
            vector_store.clear()
            st.session_state.chat_history = []
            st.session_state.last_result = None
            st.rerun()

    st.divider()
    st.markdown("### Retrieval settings")
    top_k = st.slider("Chunks to retrieve", min_value=1, max_value=10, value=5)
    threshold = st.slider(
        "Cosine-distance threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
        help="Lower values are stricter. Higher values admit less-similar chunks.",
    )
    st.caption(f"LLM: `{os.getenv('GROQ_MODEL', DEFAULT_GROQ_MODEL)}`")
    st.caption(f"Embeddings: `{os.getenv('EMBEDDING_MODEL', DEFAULT_EMBEDDING_MODEL)}`")


# ---------------------------------------------------------------------------
# Main workspace
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="medlit-header">
      <h1>🧬 MedLit RAG</h1>
      <p>Explore biomedical research papers with retrieval-grounded answers and source references.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

vector_store = get_vector_store()
paper_count = len(vector_store.indexed_files())
chunk_count = vector_store.count()

metric_columns = st.columns(3)
metric_columns[0].metric("Papers indexed", paper_count)
metric_columns[1].metric("Text chunks", chunk_count)
metric_columns[2].metric("Embedding dimensions", 768)

st.divider()

if chunk_count == 0:
    st.info("Upload a text-based research PDF from the sidebar to start building your literature collection.")
    st.stop()

if not api_key:
    st.error(
        "GROQ_API_KEY is not configured. Add it to your local `.env` file "
        "or your deployment's Streamlit secrets."
    )
    st.stop()

st.markdown("### Ask your research question")
query = st.text_area(
    "Question",
    placeholder=(
        "For example: What mechanisms link endoplasmic-reticulum stress "
        "to cardiac dysfunction in the indexed papers?"
    ),
    height=110,
    label_visibility="collapsed",
)

ask_column, clear_column = st.columns([1, 5])
with ask_column:
    ask_clicked = st.button("Search literature", use_container_width=True)
with clear_column:
    if st.button("Clear chat history"):
        st.session_state.chat_history = []
        st.session_state.last_result = None
        st.rerun()

if ask_clicked:
    if not query.strip():
        st.warning("Enter a research question first.")
    else:
        try:
            with st.spinner("Retrieving relevant passages and generating an answer…"):
                result = rag_answer(
                    query=query.strip(),
                    retriever=RAGRetriever(vector_store, get_embedding_manager()),
                    llm=get_llm(api_key),
                    top_k=top_k,
                    score_threshold=threshold,
                )
            st.session_state.last_result = result
            st.session_state.chat_history.append(
                {"question": query.strip(), "result": result}
            )
        except Exception as exc:
            st.error(f"The question could not be processed: {exc}")


if st.session_state.last_result:
    result = st.session_state.last_result
    similarity = max(0.0, min(1.0, float(result["retrieval_similarity"])))

    st.divider()
    st.markdown("### Answer")
    st.caption(
        "The similarity score measures how closely retrieved passages match the query; "
        "it is not a probability that the answer is correct."
    )
    st.progress(similarity, text=f"Mean retrieval similarity: {similarity:.0%}")

    info_columns = st.columns(2)
    info_columns[0].metric("Passages retrieved", result["retrieved_count"])
    info_columns[1].metric("Papers represented", len(result["sources"]))

    st.markdown(result["answer"])

    if result["sources"]:
        with st.expander("Source papers", expanded=True):
            for source in result["sources"]:
                st.text(f"{source['rank']}. {source['title']}")
                st.text(f"File: {source['source_file']}")
                st.text(
                    f"{source['authors']} · {source['year']} · "
                    f"best chunk similarity: {source['similarity']:.0%}"
                )
                if source.get("doi") and source["doi"] != "Unknown":
                    st.text(f"DOI: {source['doi']}")
                st.divider()

if len(st.session_state.chat_history) > 1:
    st.markdown("### Previous questions")
    for entry in reversed(st.session_state.chat_history[:-1]):
        with st.expander(entry["question"][:120]):
            st.markdown(entry["result"]["answer"])
            st.caption(
                f"{entry['result']['retrieved_count']} passages · "
                f"{len(entry['result']['sources'])} papers"
            )

st.caption(
    "MedLit RAG supports literature exploration only. It is not a medical device "
    "and must not be used for diagnosis or treatment decisions."
)
