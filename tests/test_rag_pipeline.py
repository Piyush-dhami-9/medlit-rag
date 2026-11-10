from types import SimpleNamespace

import pymupdf as fitz
from langchain_core.documents import Document
import numpy as np
import pytest

from rag_pipeline import (
    VectorStore,
    index_uploaded_pdf,
    process_pdf_file,
    rag_answer,
    split_documents,
)


def make_pdf_bytes(text: str) -> bytes:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    data = document.tobytes()
    document.close()
    return data


class FakeEmbeddingManager:
    def embed(self, texts):
        vectors = np.zeros((len(texts), 768), dtype=np.float32)
        for index, _ in enumerate(texts):
            vectors[index, index % 768] = 1.0
        return vectors


class FakeRetriever:
    def __init__(self, documents):
        self.documents = documents

    def retrieve(self, query, top_k=5, score_threshold=0.45):
        return self.documents


class FakeLLM:
    def invoke(self, messages):
        return SimpleNamespace(content="A grounded answer. [Researcher, 2024]")


def test_split_documents_preserves_page_metadata():
    document = Document(
        page_content="A biomedical finding. " * 100,
        metadata={"source_file": "paper.pdf", "page": 2},
    )

    chunks = split_documents([document], chunk_size=120, chunk_overlap=20)

    assert len(chunks) > 1
    assert all(chunk.metadata["source_file"] == "paper.pdf" for chunk in chunks)
    assert all(chunk.metadata["page"] == 2 for chunk in chunks)


def test_split_documents_rejects_invalid_overlap():
    with pytest.raises(ValueError, match="chunk_overlap"):
        split_documents([], chunk_size=100, chunk_overlap=100)


def test_vector_store_persists_queries_and_deletes_one_file(tmp_path):
    store = VectorStore(str(tmp_path))
    documents = [
        Document(page_content="cardiology evidence", metadata={"source_file": "a.pdf"}),
        Document(page_content="oncology evidence", metadata={"source_file": "b.pdf"}),
        Document(page_content="cardiology follow-up", metadata={"source_file": "a.pdf"}),
    ]
    vectors = np.zeros((3, 768), dtype=np.float32)
    vectors[0, 0] = 1.0
    vectors[1, 1] = 1.0
    vectors[2, 0] = 0.9
    vectors[2, 2] = 0.1

    store.add_documents(documents, vectors)
    assert store.count() == 3

    reloaded = VectorStore(str(tmp_path))
    assert reloaded.count() == 3
    assert reloaded.indexed_files() == {"a.pdf", "b.pdf"}
    assert reloaded.query(vectors[0], top_k=1)["documents"][0] == [
        "cardiology evidence"
    ]

    reloaded.delete_file("a.pdf")
    assert reloaded.count() == 1
    assert reloaded.indexed_files() == {"b.pdf"}
    assert reloaded.query(vectors[1], top_k=1)["documents"][0] == [
        "oncology evidence"
    ]

    reloaded.clear()
    assert reloaded.count() == 0


def test_vector_store_rejects_embedding_dimension_mismatch(tmp_path):
    store = VectorStore(str(tmp_path))
    document = Document(page_content="text", metadata={"source_file": "paper.pdf"})

    with pytest.raises(ValueError, match="Expected embeddings"):
        store.add_documents([document], np.zeros((1, 12), dtype=np.float32))


def test_vector_store_rejects_non_finite_embeddings(tmp_path):
    store = VectorStore(str(tmp_path))
    document = Document(page_content="text", metadata={"source_file": "paper.pdf"})
    vectors = np.zeros((1, 768), dtype=np.float32)
    vectors[0, 0] = np.nan

    with pytest.raises(ValueError, match="NaN or infinite"):
        store.add_documents([document], vectors)


def test_process_pdf_extracts_text_and_metadata(tmp_path):
    pdf_path = tmp_path / "paper.pdf"
    pdf_path.write_bytes(
        make_pdf_bytes("Research findings from 2024. DOI: 10.1234/example.2024")
    )

    pages = process_pdf_file(str(pdf_path))

    assert pages
    assert "Research findings" in pages[0].page_content
    assert pages[0].metadata["year"] == "2024"
    assert pages[0].metadata["doi"].startswith("10.1234/")


def test_index_uploaded_pdf_indexes_and_deduplicates_content(tmp_path):
    store = VectorStore(str(tmp_path))
    pdf_bytes = make_pdf_bytes("A paper about biomedical research and evidence.")
    embedding_manager = FakeEmbeddingManager()

    result = index_uploaded_pdf(
        pdf_bytes,
        "research.pdf",
        store,
        embedding_manager,
    )
    duplicate = index_uploaded_pdf(
        pdf_bytes,
        "renamed-copy.pdf",
        store,
        embedding_manager,
    )

    assert result["already_indexed"] is False
    assert result["pages"] == 1
    assert result["chunks"] >= 1
    assert duplicate["already_indexed"] is True
    assert store.count() == result["chunks"]


def test_rag_answer_returns_empty_result_without_retrievals():
    result = rag_answer("What did the paper find?", FakeRetriever([]), FakeLLM())

    assert result["sources"] == []
    assert result["retrieved_count"] == 0
    assert result["retrieval_similarity"] == 0.0


def test_rag_answer_deduplicates_source_papers():
    retrieved = [
        {
            "rank": 1,
            "distance": 0.1,
            "similarity": 0.9,
            "content": "First excerpt.",
            "metadata": {
                "source_file": "paper-a.pdf",
                "authors": "Researcher A",
                "year": "2024",
                "paper_title": "Paper A",
                "doi": "10.1000/a",
            },
        },
        {
            "rank": 2,
            "distance": 0.2,
            "similarity": 0.8,
            "content": "Second excerpt.",
            "metadata": {
                "source_file": "paper-a.pdf",
                "authors": "Researcher A",
                "year": "2024",
                "paper_title": "Paper A",
                "doi": "10.1000/a",
            },
        },
        {
            "rank": 3,
            "distance": 0.3,
            "similarity": 0.7,
            "content": "Third excerpt.",
            "metadata": {
                "source_file": "paper-b.pdf",
                "authors": "Researcher B",
                "year": "2023",
                "paper_title": "Paper B",
                "doi": "Unknown",
            },
        },
    ]

    result = rag_answer("Summarize the evidence", FakeRetriever(retrieved), FakeLLM())

    assert result["answer"].startswith("A grounded answer")
    assert result["retrieved_count"] == 3
    assert len(result["sources"]) == 2
    assert result["retrieval_similarity"] == pytest.approx(0.8)
