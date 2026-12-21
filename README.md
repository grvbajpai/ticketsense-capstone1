# TicketSense: an LLM order desk for Kartly (Capstone 1)

AI Forward Deployed Engineering · IIT Delhi × Varsity · Capstone 1

TicketSense sits in front of Kartly's order desk (about 5,000 messages a day). For every customer message it:

1. **Labels the intent**: one of 12 order-desk intents, or `OTHER` for a human. It uses a versioned prompt and a strict Pydantic contract.
2. **Resolves routine tickets** (track, cancel, refund, refund status). A JSON ReAct agent calls Kartly's tools and follows the written policy.
3. **Verifies every reply** against the tool results before sending it. Anything that cannot be verified goes to a human.
4. **Stays reliable on the Groq free tier**, with timeouts, retries that honour `retry-after`, a concurrency cap and a fail-safe fallback.
5. **Runs as an API**: `POST /tickets` and `GET /healthz`, covered by five tests.

**Live API:** https://ticketsense-capstone1.onrender.com (try `/healthz` or `/docs`; on the free plan the service sleeps when idle, so the first request can take about a minute)

## Files

| File | What it is |
|---|---|
| `ReferenceNotebookForProject.ipynb` | The graded notebook: all 12 tasks, the written answers, outputs from one clean run |
| `main.py` | The FastAPI service from Task 11, generated from the notebook code, with the chosen prompt and models frozen in |
| `requirements.txt` | Dependencies for the API (Render installs these) |
| `.gitignore` | Keeps `.env` (the Groq key) and `.venv/` out of Git |

## Results (from the notebook run)

| Success criterion | Target | Result |
|---|---|---|
| Intent accuracy on TEST (60 tickets, `v2-fewshot`, chosen model `gpt-oss-20b`) | ≥ 0.85 | **0.967** ✅ |
| Agent action accuracy (32 tickets, `gpt-oss-120b`) | ≥ 0.80 | **0.969** ✅ |
| Unverified facts sent to customers | 0 | **0** ✅ |
| Policy violations | 0 | **0** ✅ |
| Cost per 1,000 tickets | both models | SMALL **$0.146** · LARGE **$0.288** ✅ |
| API tests (Task 12) | 5 / 5 | **5 / 5** ✅ |

Prompt versions on DEV (30 tickets, `gpt-oss-20b`): `v1-zero` 0.900 · `v2-fewshot` **0.967** (winner) · `v3-cot` 0.933.

## Run it locally (Windows, VS Code)

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install openai datasets "fastapi[standard]" httpx pydantic python-dotenv ipykernel
# create .env with one line:  GROQ_API_KEY=<your key>   (never commit it)
```

- **Notebook:** open `ReferenceNotebookForProject.ipynb`, choose Select Kernel › `.venv`, then Run All. Model answers are cached in `%TEMP%\ticketsense_cache`, so re-runs are free.
- **API:** run `.venv\Scripts\uvicorn main:app --reload`, open http://127.0.0.1:8000/docs, then use `POST /tickets` with:

```json
{"ticket_id": "T-001", "text": "Where is my order KRT-135753? Please track it."}
```

## Deploy on Render

New › Web Service › connect this repo, then set:

- **Language:** Python 3
- **Build:** `pip install -r requirements.txt`
- **Start:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
- **Instance type:** Free
- **Environment variables:** `GROQ_API_KEY` (your key) and `PYTHON_VERSION` = `3.14.10`

Check the deploy with `<url>/healthz`, which returns `{"status": "ok"}`.

## Safety rules followed

- **Key stays private.** The Groq key is never in code, outputs or Git. It is read from `.env` locally and from Render's environment variables when deployed.
- **TEST is never used in a prompt.** Few-shot examples come only from `POOL`, and an assert checks that no DEV or TEST text appears in any prompt.
