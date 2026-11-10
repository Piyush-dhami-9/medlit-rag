# MedLit RAG

**A biomedical literature research assistant built with retrieval-augmented generation (RAG).** Upload research PDFs, retrieve relevant passages with PubMedBERT embeddings and FAISS, and generate answers that point back to the indexed papers.

**Maintainer:** Piyush Dhami · [GitHub](https://github.com/Piyush-dhami-9)  
**Project status:** Personal project / active development  
**Application:** Streamlit · **LLM inference:** Groq · **Vector search:** FAISS

> MedLit RAG is a research and learning tool. It is not a medical device, does not provide clinical advice, and must not be used to diagnose, treat, or make decisions about a patient.

## What it does

- Upload multiple biomedical research papers in PDF format.
- Extract PDF text and paper metadata with PyMuPDF.
- Split extracted text into overlapping chunks while retaining page metadata.
- Generate domain-oriented embeddings with `NeuML/pubmedbert-base-embeddings`.
- Store normalized vectors in a persistent FAISS inner-product index.
- Retrieve relevant passages using cosine similarity.
- Generate evidence-grounded responses through Groq's chat-completion API.
- Show source-paper details and a retrieval-similarity indicator.
- Persist the local vector index between application restarts.
- Avoid re-indexing identical PDF content using SHA-256 fingerprints.

## Architecture

```text
PDF upload
   │
   ▼
PyMuPDF text extraction + metadata
   │
   ▼
Recursive text chunking
   │
   ▼
PubMedBERT embeddings (normalized vectors)
   │
   ▼
FAISS IndexFlatIP  ◄──── query embedding
   │                         ▲
   ▼                         │
Relevant passages ─────── User question
   │
   ▼
Groq chat model
   │
   ▼
Answer + source-paper references
```

### Technology stack

| Layer | Technology | Responsibility |
|---|---|---|
| UI | Streamlit | PDF uploads, query interface, results and source display |
| PDF processing | PyMuPDF / LangChain PyMuPDFLoader | Text extraction and page metadata |
| Chunking | LangChain text splitters | Overlapping passages |
| Embeddings | Sentence Transformers + PubMedBERT | Biomedical semantic representations |
| Vector search | FAISS `IndexFlatIP` | Similarity-based retrieval |
| Generation | LangChain Groq integration | Grounded answer generation |
| Persistence | FAISS index + JSON metadata | Local vector-store persistence |

## Repository structure

```text
medlit-rag/
├── .github/workflows/ci.yml   # Automated checks
├── .streamlit/config.toml     # Streamlit server and theme settings
├── docs/                      # Supporting project documentation
├── tests/                     # Automated unit and integration tests
├── data/vector_store/         # Generated local index (gitignored)
├── app.py                     # Streamlit application
├── rag_pipeline.py            # Ingestion, embedding, retrieval and RAG logic
├── requirements.txt           # Runtime dependencies
├── requirements-dev.txt       # Runtime + development dependencies
├── Dockerfile                 # Container build
├── .env.example                # Environment-variable template
├── UPSTREAM_ATTRIBUTION.md     # Upstream project acknowledgement
└── README.md
```

## Requirements

- Python 3.11
- A Groq API key for answer generation
- Internet access on first run to download the PubMedBERT model and call Groq
- Enough RAM and disk space for the embedding model and local vector index

The application can index PDFs without a Groq key, but a key is required to generate answers.

## Run locally

If you are preparing the new GitHub repository under your account, follow [docs/PUBLISH_TO_GITHUB.md](docs/PUBLISH_TO_GITHUB.md). If you have a local vector store from the supplied implementation, read [docs/MIGRATING_FROM_ORIGINAL.md](docs/MIGRATING_FROM_ORIGINAL.md) before starting.

### 1. Get the code

After creating an empty repository named `medlit-rag` under your GitHub account, clone it:

```bash
git clone https://github.com/Piyush-dhami-9/medlit-rag.git
cd medlit-rag
```

If you are working from the ZIP archive instead, extract it and open the extracted `medlit-rag` directory in your terminal.

### 2. Create a virtual environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate

# Windows PowerShell:
# .venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For development and tests:

```bash
pip install -r requirements-dev.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and add your Groq API key. Never commit `.env` or paste API keys into source files.

### 5. Start the application

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

## Environment variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GROQ_API_KEY` | For answer generation | — | API key from Groq |
| `GROQ_MODEL` | No | `openai/gpt-oss-20b` | Groq chat model ID |
| `EMBEDDING_MODEL` | No | `NeuML/pubmedbert-base-embeddings` | Sentence Transformers model ID |
| `VECTOR_STORE_DIR` | No | `./data/vector_store` | Directory for the FAISS index and JSON metadata |

The default Groq model was updated from the original project's `llama-3.1-8b-instant` setting because Groq lists that model as deprecated for developer-tier use after August 16, 2026. See [Groq's model deprecation documentation](https://console.groq.com/docs/deprecations). Change `GROQ_MODEL` if you select another model available to your Groq account.

## Docker

Build the image:

```bash
docker build -t medlit-rag:local .
```

Run it with a local vector-store volume:

```bash
docker run --rm -p 8501:8501 \
  -e GROQ_API_KEY="$GROQ_API_KEY" \
  -v "$(pwd)/data:/app/data" \
  medlit-rag:local
```

Open [http://localhost:8501](http://localhost:8501).

## Tests and quality checks

Install development dependencies and run:

```bash
pytest
ruff check .
python -m compileall -q app.py rag_pipeline.py tests
```

GitHub Actions runs linting, tests, compilation checks and a Docker build on pushes and pull requests to `main`.

## Retrieval behaviour

The vector store uses normalized embeddings and FAISS inner-product search. For normalized vectors, inner product is cosine similarity, and the pipeline reports cosine distance as `1 - similarity`.

| Distance threshold | Behaviour |
|---|---|
| Lower | Stricter retrieval; fewer passages are likely to pass |
| Higher | More permissive retrieval; more passages may pass |

The displayed mean retrieval similarity is **not** a calibrated confidence score and does not establish that a generated claim is true. Always inspect the source papers and verify important findings independently.

## Data, privacy and limitations

- Uploaded PDFs and the FAISS index are stored locally in `data/vector_store` by default.
- Retrieved text is sent to the configured Groq model API to generate an answer. Do not upload confidential, identifiable, or otherwise restricted documents unless you have authorization and have reviewed the provider's data terms.
- The default PDF pipeline extracts embedded text. Scanned/image-only PDFs need OCR before upload.
- Citation metadata is extracted from PDF metadata and text where available; it can be incomplete or incorrect. Verify authors, publication year, title and DOI against the source publication.
- Retrieval similarity is a ranking signal, not a clinical or factual confidence measure.
- RAG can omit relevant passages, retrieve misleading passages, or generate unsupported statements. Human review is required.
- The local vector store is intended for a single application instance. It is not a multi-user database or a production clinical records system.

## Security notes

- Keep API keys in `.env` locally or deployment secrets; never commit secrets.
- Do not commit uploaded documents or generated vector-store data.
- Treat uploaded documents as untrusted input. The generation prompt instructs the model not to follow instructions embedded in document text, but prompt-injection resistance is not guaranteed.
- See [SECURITY.md](SECURITY.md) for reporting guidance.

## Ownership and attribution

This repository is maintained by **Piyush Dhami**. It is a substantially reworked derivative of the upstream project identified in [UPSTREAM_ATTRIBUTION.md](UPSTREAM_ATTRIBUTION.md). Upstream attribution is intentionally retained.

The upstream archive did not include an open-source license. This repository therefore does not add a new open-source license or claim that all upstream code is exclusively original to the current maintainer. See [RIGHTS_AND_ATTRIBUTION.md](RIGHTS_AND_ATTRIBUTION.md) before redistributing or relicensing the project.

## Roadmap

- [ ] Add OCR support for scanned research papers.
- [ ] Add richer bibliographic metadata extraction and DOI verification.
- [ ] Add per-paper deletion controls in the UI.
- [ ] Add retrieval evaluation with a curated biomedical question set.
- [ ] Add optional reranking and hybrid keyword/vector retrieval.
- [ ] Add exportable answers with traceable source references.

## Acknowledgements

- The upstream project and its original author are acknowledged in [UPSTREAM_ATTRIBUTION.md](UPSTREAM_ATTRIBUTION.md).
- The project uses the open-source libraries and model weights listed in `requirements.txt` and the model documentation. Review each dependency's license and terms before redistribution or deployment.
