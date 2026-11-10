# Migrating from the supplied project archive

The supplied project used `index.faiss` plus a Python pickle file named `metadata.pkl`. MedLit RAG uses `index.faiss` plus `metadata.json` instead. The new metadata format avoids loading arbitrary Python objects from a pickle file.

The supplied ZIP did not include a populated vector store, so a fresh checkout can simply start the app and upload the PDFs again.

If you already have a local vector store from the earlier implementation:

1. Stop the Streamlit app.
2. Back up the complete `data/vector_store` directory.
3. Remove the old generated index files from the active data directory.
4. Start MedLit RAG and upload the source PDFs again to rebuild the index in the JSON-backed format.

The application intentionally does not auto-load or convert `metadata.pkl`, because Python pickle files can execute code when deserialized. Keep the backup until you have verified the new index.
