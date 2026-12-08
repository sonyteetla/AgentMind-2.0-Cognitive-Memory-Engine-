# AgentMind — corrected review build

This is a source-only revision of the uploaded AgentMind project, not a new application. The frontend and existing feature modules are preserved. Your original ZIP was not changed. Test conversations, data, dependency directories and secrets are deliberately excluded.

## Start on Windows (Command Prompt)

Extract this ZIP into a NEW folder, e.g. C:\Users\Sony\Desktop\AgentMind-fixed. Open the extracted `agentmind` directory. Do not overwrite your original project. Stop the old backend/frontend terminals if they are running so ports 8000/5173 are free.

Terminal 1, from the extracted agentmind directory:

```bat
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

If Python 3.12 actually launches on your PC, it is also suitable. Use the interpreter that installed the dependencies successfully.

Terminal 2, from the same extracted directory:

```bat
cd frontend
npm ci
npm run dev
```

Open http://localhost:5173. Set User ID to `review_test_01` and Session to `session_1`. No Antigravity subscription is needed to run the app.

## Manual review sequence

| Input | Expected |
|---|---|
| I completed my Java project yesterday. | Event retained |
| Hey, I am Sony & I work in Manipal Hospital. | Two atomic personal facts retained |
| Which hospital do I work at? | Manipal Hospital |
| Who is my current employer? | Manipal Hospital |
| Actually, I now work at News. | SUPERSEDE preserves prior employment |
| Where am I currently employed? | News |
| Where did I work previously? | Manipal Hospital |
| I currently work at News. | MERGE, not ADD |
| Fix it. | Clarification, no new fact |
| What is my employee ID? | NO_EVIDENCE |
| Where do I work and what is my name? | Both answers, no irrelevant Java evidence |

Change only Session to session_2 and ask the employer question to verify cross-session recall. Restart the backend and ask again for persistence. Change User ID to a fresh value and verify there is no evidence.

## Enable learned embeddings (optional)
Stop backend; from root:
```bat
.venv\Scripts\python.exe -m pip install -r requirements-ai.txt
```
In .env set AGENTMIND_EMBEDDING_BACKEND=sentence_transformers and leave the model all-MiniLM-L6-v2 and dimension 384. Restart backend with connectivity for first model download. Explicit mode fails instead of silently substituting hashing when initialization fails. Existing stored embeddings with differing model versions are re-embedded at startup. Observe effective provider in UI/health. Auto mode still allows fallback.

## Use a real response model (optional)
The original Ollama or OpenAI-compatible HTTP integration is preserved. Install and start an Ollama server separately, and ensure the configured model actually exists locally. In .env set:
```
AGENTMIND_LLM_PROVIDER=ollama
AGENTMIND_LLM_MODEL=llama3.2
AGENTMIND_LLM_BASE_URL=http://localhost:11434
```
The model name must match your installed model. Restart backend. XAI reports the provider that actually generated a reply; unavailable remote model falls back with a visible label. Personal fact extraction and routing in this revision are still primarily deterministic; LLM synthesis does not make those components LLM-powered. No external model or API credential was available for live testing here.

## MongoDB (optional)
Install and start a MongoDB instance separately, or provide a trusted connection URI. Set AGENTMIND_STORAGE_MODE=mongodb and AGENTMIND_MONGODB_URI to your actual URI in .env, then restart. Explicit MongoDB mode fails on inability to connect rather than silently falling back. Local JSON data is not automatically imported into MongoDB; use a fresh database first. Do not copy .env or secrets into Git.

## Scope and test results
See docs/revision_report.md and docs/test_results.txt. This is a corrected offline-first review build, not a production-ready general AI memory service. Run the manual review sequence and verify model/database integration independently before claiming those integrations or deploying externally.
