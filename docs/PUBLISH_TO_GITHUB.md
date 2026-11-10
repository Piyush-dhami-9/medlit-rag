# Publish MedLit RAG to your GitHub account

The supplied ZIP did not contain a `.git` directory, so it does not include the upstream repository's commit history. Publish this cleaned project as a new repository under your own account rather than pretending that the upstream GitHub repository has been transferred.

## 1. Extract and open the project

Extract the ZIP and open the `medlit-rag` folder in Terminal.

## 2. Check what will be committed

```bash
git status --short
```

Confirm that `.env`, `.streamlit/secrets.toml`, private PDFs and `data/` are not listed. These are excluded by `.gitignore`.

## 3. Set your Git identity

Use the name and email address associated with your GitHub account:

```bash
git config user.name "Piyush Dhami"
git config user.email "YOUR_GITHUB_NOREPLY_OR_VERIFIED_EMAIL"
```

Replace the email placeholder; do not commit the placeholder literally.

## 4. Create a fresh repository and push

Install and authenticate the GitHub CLI first (`gh auth login`), then run:

```bash
git init -b main
git add .
git commit -m "Initialize MedLit RAG"
gh repo create medlit-rag --private --source=. --remote=origin --push
```

The command above creates a **private** repository by default. If you deliberately want a public repository, replace `--private` with `--public` after reviewing the code, upstream permission, dependency/model terms and data-handling notes.

GitHub's official guidance also supports creating an empty repository and pushing an existing local repository with `git remote add origin ...` followed by `git push -u origin main`: https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github

## 5. Configure secrets and deployment

Add `GROQ_API_KEY` as a repository or deployment secret. Do not put the key in README, source code, workflow YAML or committed `.env` files. Configure `GROQ_MODEL`, `EMBEDDING_MODEL` and `VECTOR_STORE_DIR` only when you need to override their documented defaults.

## Important distinction

This creates a new repository owned by your GitHub account. It does not transfer the original `Sahilsr10/medical-rag` repository, its stars, issues, releases, watchers or commit history. A true GitHub repository transfer must be initiated by an authorized owner of the original repository.
