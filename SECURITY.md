# Security policy

## Supported version

Security fixes are made against the current `main` branch.

## Reporting a vulnerability

Please do not publish API keys, private PDFs, personal information or exploit details in a public issue. Contact the maintainer through the contact method listed on the maintainer's GitHub profile and provide a concise reproduction, impact assessment and affected version.

## Security expectations

- Keep `GROQ_API_KEY` in environment variables or deployment secrets.
- Never commit `.env`, private research documents or `data/vector_store` contents.
- Treat uploaded PDFs and their extracted text as untrusted input.
- Do not use this application to process patient-identifiable or confidential clinical data without appropriate authorization, security review and provider approval.
