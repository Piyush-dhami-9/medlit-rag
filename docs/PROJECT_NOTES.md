# Project notes

## Rework summary

This repository reworks the supplied Medical Research RAG application into MedLit RAG. The current version keeps the Streamlit + PubMedBERT + FAISS + Groq architecture while adding stronger validation, clearer configuration and maintenance scaffolding.

## Notable implementation changes

- Replaced the old pickle metadata persistence with JSON metadata.
- Added index/metadata consistency checks and embedding shape validation.
- Implemented per-file deletion by rebuilding the FAISS flat index from retained vectors.
- Added SHA-256 content fingerprints to avoid duplicate indexing when filenames differ.
- Added PDF text-extraction checks and DOI extraction where a DOI appears in the first page text.
- Added a prompt instruction to treat paper text as untrusted reference content.
- Changed the result metric from an ambiguous "confidence" label to mean retrieval similarity.
- Removed the upstream hosted-demo URL and corrected the vector-store documentation.
- Updated the Groq default model to `openai/gpt-oss-20b`; the original `llama-3.1-8b-instant` setting is deprecated for developer-tier use.
- Added automated tests, linting, compilation checks and a Docker build to CI.

## Known limitations

- The PDF pipeline does not perform OCR.
- Metadata extraction is heuristic and needs validation against bibliographic databases.
- The FAISS flat index is appropriate for a small personal project, not a multi-tenant production service.
- No end-to-end tests against live Groq credentials are run in CI.
- The upstream source did not provide a license file; see `RIGHTS_AND_ATTRIBUTION.md`.
