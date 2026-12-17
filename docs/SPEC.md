# Spec: ReviewInsight — LLM-powered Vietnamese Customer Feedback Analysis

> Status: **DRAFT v0.1** — awaiting review
> Owner: Khang · Last updated: 2026-11-21
> Project 1 of 3 in the AI Engineering portfolio (simple → complex).

---

## 1. Objective

### 1.1 Problem

A Vietnamese online phone retailer receives thousands of product reviews and customer messages every week across its e-commerce storefronts. Today:

- Nobody reads them all, so recurring product defects (battery, overheating, screen) are noticed weeks late.
- Urgent complaints (defective unit, refund demand, threat of public escalation) sit in the same queue as "great phone, 5 stars" and get answered late.
- Management has no weekly view of *what* customers are unhappy about, only an average star rating.

### 1.2 Solution

An HTTP service that turns raw Vietnamese review text into **structured, validated JSON**:

- **Aspect-based sentiment**: which product aspects are mentioned (battery, camera, price…) and the sentiment of each, with the supporting text span.
- **Urgency** (`low | medium | high`) and **routing** (which team should handle it).
- **Aggregated insights** over a date range (top negative aspects, urgent-ticket count, trend).

Single requests are synchronous. Bulk imports run as an async batch job.

### 1.3 Users

| User | Need |
|---|---|
| Customer-service lead | Sees urgent tickets first, routed to the right team |
| Product manager | Weekly report of negative aspects per product |
| Developer integrating the service | Stable, documented REST API with predictable errors |

### 1.4 Why an LLM (and proof that it is worth it)

A supervised TF-IDF + Logistic Regression baseline is trained on the same data. The project must show, with numbers, where the LLM wins (zero training data needed for new fields such as urgency and routing, evidence spans, robustness to slang and teencode) and where it loses (cost, latency, possibly raw F1 on fixed labels). **If the baseline beats the LLM on aspect F1, the README reports that honestly.** That finding is a valid result, not a failure.

### 1.5 AI Engineering concepts practiced

Prompt engineering (zero-shot, few-shot, dynamic few-shot) · structured output and schema validation · embeddings for example selection · offline evaluation against ground truth · hand annotation with a rubric · cost/latency/quality trade-off analysis · tracing and prompt versioning (Langfuse) · caching · retries, timeouts, fallback model · treating user text as untrusted input · API serving · containerization · CI with an eval gate · cloud deployment.

---

## 2. Scope

### Must have (v1.0)
1. `POST /v1/analyze`: analyze one review synchronously.
2. `POST /v1/batch` and `GET /v1/batch/{job_id}`: async batch of up to 1,000 reviews.
3. `GET /v1/insights`: aggregates over a date range.
4. Persistence of reviews, analyses and jobs in Supabase Postgres.
5. Exact-match result cache keyed by `(text_hash, model, prompt_version)`.
6. Langfuse tracing on every LLM call, plus prompts managed and versioned in Langfuse.
7. Offline evaluation harness and a results report comparing at least 7 configurations (see §7).
8. Docker image, `docker compose` local stack, deployment to Azure Container Apps.
9. GitHub Actions CI: lint, type check, tests, eval smoke gate. CD on version tag.

### Should have
- CORS allowlist (`CORS_ORIGINS`) and a stable OpenAPI schema, so the future Next.js frontend can generate typed clients (`openapi-typescript`).
- Per-API-key rate limiting.
- Adversarial set (prompt injection inside review text) included in the eval.

### Won't have (this project)
- Frontend UI in v1.0: a Next.js app will be built *after* the API is done, as a separate milestone with its own spec.
- RAG, agents, multi-turn chat (covered by Projects 2 and 3).
- User accounts or OAuth: a static API key per environment is enough.
- PII redaction (covered in Project 3).
- Fine-tuning.

---

## 3. Tech Stack

| Concern | Choice | Notes |
|---|---|---|
| Language | Python 3.11 | |
| Package manager | `uv` | Lockfile committed |
| API | FastAPI + Pydantic v2 + Uvicorn | |
| LLM orchestration | LangChain (`langchain-google-genai`) | `with_structured_output(PydanticModel)` |
| Models | `gemini-3.1-flash-lite`, `gemini-3.5-flash-lite` | Configured by env, never hard-coded |
| Embeddings | `gemini-embedding-2` | Only for dynamic few-shot example selection, in-memory cosine (no vector DB) |
| Observability | Langfuse Cloud (Hobby tier), confirmed | Tracing, prompt management, datasets, experiment scores |
| Database | Supabase (managed Postgres) | Accessed with SQLAlchemy 2 (async) + asyncpg; migrations with Alembic |
| Retry | `tenacity` | |
| Baseline ML | scikit-learn | TF-IDF + one-vs-rest Logistic Regression |
| Config files | PyYAML (`safe_load` only) + `types-PyYAML` (dev) | Eval configs, prompt templates, pricing (approved 2026-11-21) |
| Frontend (later) | Next.js | Separate milestone after v1.0 API; consumes OpenAPI-generated types |
| Container | Docker (multi-stage, non-root) | |
| Registry | GitHub Container Registry (GHCR) | Free; saves Azure credit |
| Hosting | Azure Container Apps (Azure for Students) | `min-replicas=0` to scale to zero |
| CI/CD | GitHub Actions | Azure login via OIDC (no long-lived secrets) |
| Quality | ruff, ruff-format, mypy (strict on `src/`), pytest (+ pytest-asyncio, pytest-cov), pre-commit, gitleaks | |
| Test HTTP client | `httpx2` (dev only) | Required by Starlette's `TestClient`; replaces `httpx`, which Starlette deprecated (approved 2026-11-21) |

Exact library versions are pinned in `uv.lock`. Model pricing lives in `config/pricing.yaml`, filled from the official Gemini pricing page at implementation time. **No prices are hard-coded from memory.**

---

## 4. Data

### 4.1 Labeled dataset: UIT-ViSFD
Vietnamese Smartphone Feedback Dataset from UIT (Vietnamese e-commerce smartphone reviews, about 11k comments, 10 aspects × 3 sentiments, official train/dev/test split).

Aspects: `SCREEN, CAMERA, FEATURES, BATTERY, PERFORMANCE, STORAGE, DESIGN, PRICE, GENERAL, SER&ACC`. Sentiments: `positive, negative, neutral`.

- **train** → baseline training and the pool of few-shot examples (never used for scoring).
- **dev** → prompt iteration.
- **test** → final reported numbers only. A fixed, stratified 500-review sample (`seed=42`) is used for routine runs because of API rate limits. The full test split is used once for the final report.

**Source (verified 2026-11-21):** `https://github.com/LuongPhan/UIT-ViSFD/raw/main/UIT-ViSFD.zip` (≈940 KB). It contains `Train.csv` (7,786), `Dev.csv` (1,112) and `Test.csv` (2,224), with columns `index, comment, n_star, date_time, label`.

- Label format: `{BATTERY#Positive};{CAMERA#Negative};`. The special token `{OTHERS};` means "also talks about something outside the 10 aspects". It co-occurs with real aspects in about 20% of rows, so it is **ignored** when parsing. A row whose only token is `{OTHERS}` (115 in train) maps to an empty `aspects` list. *(Corrected 2026-11-21 after profiling the data: an earlier draft said OTHERS means "no aspect".)*
- Dates are day-first (`9/7/2020` is 9 July 2020). About 11% of rows have relative dates (`2 tuần trước`) with no anchor; they are stored as `null`.
- **Known imbalance** (train): `STORAGE` has only 91 labels in total and `SCREEN#Neutral` only 56. Macro-F1 is therefore noisy, which is why micro pair F1 is the primary metric and per-aspect support is always reported.
- **Terms:** free for research use, and the paper must be cited (SA2SL, KSEM 2021). Commercial use requires contacting the authors. This is a non-commercial portfolio project, so the README cites the paper, and the raw data is **not** committed. `scripts/download_data.py` fetches it and checks its SHA-256.

### 4.2 Hand-labeled set: urgency and routing
ViSFD has no urgency or routing labels, so we create **150 reviews** (sampled from ViSFD test plus 20 adversarial examples), labeled by hand against the rubric below. They are stored in `evals/data/urgency_routing_gold.jsonl`.

**Urgency rubric**
| Level | Definition | Example signal |
|---|---|---|
| `high` | Defect or safety issue, refund/return demand, or threat to escalate publicly | "pin phồng", "máy nóng ran", "đòi hoàn tiền", "sẽ báo lên…" |
| `medium` | Clear negative experience without a demand for action | "camera chụp tối", "giao hàng chậm" |
| `low` | Positive, neutral or mixed with no complaint requiring follow-up | "máy đẹp, pin trâu" |

**Routing**: `product` (hardware or software aspects) · `customer_service` (service, delivery, accessories, warranty) · `sales_pricing` (price, promotion) · `none` (no action needed). When several apply, route by the highest-urgency issue.

Built in T18 (2026-12-09): 130 ViSFD rows (26 per star rating from `test_500`, seed 42) and 20
adversarial rows (5 each: prompt injection, teencode, emoji-only, mixed languages). ViSFD rows
store the test index and labels only, never the text. The labelling guide, the decision rules
for hard cases, the decision log and the label distribution are in `evals/LABELING.md`.
Distribution: urgency 36 low / 71 medium / 43 high; route 107 product, 4 customer_service,
3 sales_pricing, 36 none. Service and pricing routes have too few rows for a reliable
per-class score.

### 4.3 Database schema (Postgres)

```
reviews          (id uuid pk, text text, text_hash char(64) unique, source text, product_id text null, created_at timestamptz)
analyses         (id uuid pk, review_id fk, model text, prompt_name text, prompt_version int,
                  fewshot text,                                      -- none | static | dynamic
                  result jsonb, urgency text, route_to text,
                  input_tokens int, output_tokens int, cost_usd numeric(12,8), latency_ms int,
                  langfuse_trace_id text null, created_at timestamptz,
                  unique(review_id, model, prompt_version, fewshot))
analysis_aspects (analysis_id fk, aspect text, sentiment text,       -- flattened for aggregation
                  pk(analysis_id, aspect))
batch_jobs       (id uuid pk, status text, total int, succeeded int, failed int,
                  created_at timestamptz, finished_at timestamptz null)
batch_items      (job_id fk, position int, analysis_id fk null,      -- one row per review
                  error_code text null, pk(job_id, position))        --   of a batch job (T15)
```

Decided in T11 (2026-12-05):
- `analyses.fewshot` is part of the unique key, which is also the exact-match cache key (T14):
  prompt v3 serves both few-shot strategies, so a strategy change must be a cache miss.
- Label columns (`aspect`, `sentiment`, `urgency`, `route_to`, `fewshot`, `status`) are `text`
  with a CHECK generated from the domain enums, not Postgres ENUM types: adding a label is a
  one-line migration. `batch_jobs.status` is `pending | running | completed | failed`.
- Foreign keys cascade on delete. `text_hash` is the sha256 hex of the normalized text; the
  text itself is stored as written. Indexes on `reviews.created_at` and `reviews.product_id`
  for `/insights`. Every constraint has a deterministic name (for Alembic).
- Row level security is enabled on every table, with no policy: Supabase exposes the public
  schema through its Data API to anyone holding the anon key, and RLS denies those roles
  everything. The app connects as the table owner, which RLS does not restrict.

Decided in T15 (2026-12-09):
- A batch item is pending (`analysis_id` and `error_code` both NULL), succeeded
  (`analysis_id`) or failed (`error_code`); a CHECK forbids both. `error_code` is one of
  `llm_unavailable | llm_invalid_output | internal_error`, the API's error codes.
- An item points at its analysis instead of copying it: a text already analysed (cache) or
  sent twice in one batch shares one `analyses` row. The review text of a pending item is
  only in memory. Completing an item and counting it on its job is one transaction, and
  only a pending item is completed, so a retried write never counts twice.

---

## 5. API Contract

All endpoints are under `/v1` and require the `X-API-Key` header, except `/healthz` and `/readyz`. Every response carries an `X-Request-ID` header, and LLM responses also carry `X-Trace-ID` (the Langfuse trace id).

### `POST /v1/analyze`
Request:
```json
{ "text": "Máy đẹp, pin trâu nhưng camera chụp đêm hơi tệ, shop giao chậm", "source": "shopee", "product_id": "ip15-128" }
```
Response `200`:
```json
{
  "review_id": "6f1c…",
  "aspects": [
    { "aspect": "DESIGN",  "sentiment": "positive", "evidence": "Máy đẹp" },
    { "aspect": "BATTERY", "sentiment": "positive", "evidence": "pin trâu" },
    { "aspect": "CAMERA",  "sentiment": "negative", "evidence": "camera chụp đêm hơi tệ" },
    { "aspect": "SER&ACC", "sentiment": "negative", "evidence": "shop giao chậm" }
  ],
  "urgency": "medium",
  "route_to": "customer_service",
  "meta": { "model": "gemini-3.1-flash-lite", "prompt_version": 3, "cached": false, "latency_ms": 840 }
}
```
Validation: `text` is 1–2,000 characters after trimming; `evidence` must be a substring of the input (checked server-side; failures trigger a repair retry).
`source` defaults to `"api"` (1–50 characters), `product_id` is optional (up to 100); unknown fields are rejected. The response carries `X-Trace-ID` when Langfuse tracing is on. The review is stored only when the analysis is accepted: a 502 or 503 stores nothing. `meta.model` is the model that produced the stored answer (the fallback, if it was used); `meta.latency_ms` is this request's model time. An identical review (same normalized text, primary model, prompt version and few-shot strategy) is answered from storage with `meta.cached: true`, `latency_ms: 0` and no `X-Trace-ID`; answers from the fallback model are not reused (T14). `FEWSHOT_STRATEGY` selects zero-shot, static or dynamic examples; the prompt under `PROMPT_LABEL` must match it (zero-shot v2 or few-shot v3), or the app refuses to start. The example pool (train reviews and their embeddings) is loaded at startup from the private table `fewshot_examples`, in chunks. A dynamic selection that fails or takes over 5 s degrades to the static examples; such answers are stored with `fewshot = "static"` and not reused for dynamic cache lookups (T13b).

### `POST /v1/batch` → `202 { "job_id": "…" }`; `GET /v1/batch/{job_id}` → status, counts, and a results URL when done
Request: `{ "items": [ { "text": "…", "source": "…", "product_id": "…" }, … ] }`, 1–1,000 items,
each validated like a `/v1/analyze` body; one invalid item rejects the whole batch with `422`
(the message names it, e.g. `body.items.1.text`) and nothing is stored. The `202` carries a
`Location: /v1/batch/{job_id}` header. Without a configured model the batch is `503 llm_unavailable`.

`GET /v1/batch/{job_id}` returns `job_id, status, total, succeeded, failed, created_at,
finished_at, results_url`; `results_url` is set once the job has ended (`completed` or
`failed`). A job is `completed` when it ran to the end, even if some items failed; their
count is in `failed`. Unknown job: `404 not_found`.

`GET /v1/batch/{job_id}/results?offset=0&limit=100` (`limit` 1–1,000) returns the items in
request order: `{ job_id, total, offset, limit, next_offset, items: [ { position, status,
result, error_code } ] }`. `status` is `succeeded | failed | pending`; `result` holds
`review_id, aspects, urgency, route_to, model, prompt_version`; `next_offset` is `null` on
the last page.

Every item goes through the same service as `/v1/analyze` (cache included). Concurrency is
bounded by one `asyncio.Semaphore` shared by all jobs (`BATCH_CONCURRENCY`, default 5, 1–50).
Jobs run in-process. **Known limitation:** jobs in progress are lost on restart and marked
`failed` at startup. This is documented, not hidden.

### `GET /v1/insights?from=2026-11-01&to=2026-11-21&product_id=…&top=5`
Returns count by urgency, the top negative aspects with counts, and daily negative-share per aspect.
Response:
```json
{
  "from": "2026-11-01", "to": "2026-11-21", "product_id": null, "timezone": "Asia/Ho_Chi_Minh",
  "reviews": 20,
  "urgency": { "low": 13, "medium": 6, "high": 1 },
  "top_negative_aspects": [ { "aspect": "BATTERY", "negative": 2, "mentions": 3 } ],
  "daily": [ { "date": "2026-11-02", "aspect": "BATTERY", "mentions": 3, "negative": 1, "negative_share": 0.3333 } ]
}
```
Decided in T16 (2026-12-09):
- Each review counts once, with its latest analysis (a review can have several: another
  model, prompt version or few-shot strategy). Reviews without an analysis are not counted.
- Days are Vietnamese calendar days (`Asia/Ho_Chi_Minh`, fixed); the date is when the review
  was received (`reviews.created_at`). `from` and `to` are required and inclusive, `to >= from`,
  at most 366 days.
- `product_id` (optional, 1–100 characters) filters to one product. `top` (1–10, default 5)
  limits the ranking, which is ordered by negative mentions, then aspect name; aspects with no
  negative mention are left out. `daily` lists only days and aspects with a mention, sorted
  by date then aspect; `negative_share` is rounded to 4 decimals.
- Unknown query parameters are `422`, like unknown body fields.
- All aggregates are computed in SQL (`db/queries.py`): three queries over one CTE.

### Errors
JSON body `{ "error": { "code": "...", "message": "...", "request_id": "..." } }`.
| HTTP | code | When |
|---|---|---|
| 401 | `unauthorized` | Missing or invalid API key |
| 422 | `invalid_input` | Validation failed |
| 429 | `rate_limited` | The API key exceeded `RATE_LIMIT_PER_MINUTE` (with `Retry-After`, T17) |
| 502 | `llm_invalid_output` | Schema still invalid after the repair retry |
| 503 | `llm_unavailable` | Primary and fallback models both failed or timed out (with `Retry-After`) |
| 404 | `not_found` | Unknown route or resource (added in T12) |
| 405 | `method_not_allowed` | Wrong HTTP method; the `Allow` header lists the right ones (T12) |
| 500 | `internal_error` | Unhandled error; generic message, details only in the logs (T12) |
| 503 | `not_ready` | `/readyz` only: the database does not answer (T12) |

Every error, including FastAPI validation and Starlette routing errors, uses this envelope.
A body that cannot be decoded at all (e.g. invalid UTF-8) is `400` with code `invalid_input`;
a decodable body that fails validation is `422`.
Messages never echo request values, model output or exception details; those go to the
logs, which carry the same `request_id` (also returned as `X-Request-ID`). A caller's own
`X-Request-ID` is kept if it matches `[A-Za-z0-9._-]{1,128}`, otherwise a new one is
generated. `API_KEYS` holds comma-separated keys (several, for rotation); with none
configured every `/v1` request is refused, and production requires keys of 32+ characters.

### Rate limiting, CORS and the OpenAPI contract (T17, decided 2026-12-09)
- **Rate limit:** a token bucket per API key, in memory (`api/ratelimit.py`, no dependency).
  Each key holds `RATE_LIMIT_PER_MINUTE` tokens (default 60, 1–10,000; burst = the same
  number), refilled continuously. Every `/v1` call takes one token, `POST /v1/batch`
  included (its model spend is bounded by `BATCH_CONCURRENCY` and the 1,000-item cap).
  Authentication runs first: an invalid key is `401` and never gets a bucket. A refused
  request takes no token and gets `429 rate_limited` with `Retry-After` in whole seconds,
  rounded up. Health probes are not limited. **Known limitation:** buckets are per process,
  so N replicas would allow N × the limit; one replica today, a shared store (Redis) if that
  changes.
- **CORS:** `CORS_ORIGINS` is an allowlist of exact origins (`scheme://host[:port]`, no path,
  no `*`), empty by default (no cross-origin call). Methods `GET`, `POST`; request headers
  `Content-Type`, `X-API-Key`, `X-Request-ID`; exposed headers `Location`, `Retry-After`,
  `X-Request-ID`, `X-Trace-ID`; no credentials (the key is a header, never a cookie);
  preflights cached 10 minutes. CORS is the outermost middleware, so `401`/`429` responses
  carry CORS headers too. An unhandled `500` does not (Starlette answers it outside user
  middleware); its details are in the logs under the request id.
- **Contract:** `tests/contract/openapi.snapshot.json` is the committed OpenAPI document
  (sorted keys). Any API change fails `tests/contract/test_openapi.py` until the snapshot is
  regenerated with `UPDATE_OPENAPI_SNAPSHOT=1 uv run pytest tests/contract` and its diff is
  reviewed in the PR. The frontend generates its types from this document.

---

## 6. LLM Pipeline Design

```
text ─► normalize (NFC, trim, collapse whitespace) ─► hash ─► cache lookup ──hit──► return
                                                         │miss
                                                         ▼
                 select few-shot examples (static | dynamic via embeddings)
                                                         ▼
           prompt (from Langfuse, label=production) ─► Gemini (structured output)
                     │  timeout 15s, retry ×3 on 429/5xx (exp. backoff + jitter)
                     │  on final failure ─► fallback model
                                                         ▼
             validate (Pydantic + evidence ⊂ text) ──fail──► 1 repair retry ──fail──► 502
                                                         ▼
                           persist + Langfuse scores ─► return
```

- **Prompt-injection posture**: review text is untrusted data. It is wrapped in explicit delimiters, the system prompt states that instructions inside the review must be ignored, and the output is constrained by schema. The adversarial eval set measures whether this holds.
- **Prompt versioning**: prompts live in Langfuse and are mirrored in `prompts/*.yaml` in git (the source of truth for review). `scripts/sync_prompts.py` pushes a new version. The served version is pinned via env `PROMPT_LABEL`.
- **Configuration** (env, validated with `pydantic-settings`): `PRIMARY_MODEL`, `FALLBACK_MODEL`, `FEWSHOT_STRATEGY`, `FEWSHOT_K`, `PROMPT_LABEL`, `LLM_TIMEOUT_S`, `BATCH_CONCURRENCY`, `DATABASE_URL`, `GOOGLE_API_KEY`, `LANGFUSE_*`, `API_KEYS`, `CORS_ORIGINS`.

---

## 7. Evaluation

### 7.1 Experiment matrix (same fixed 500-review test sample for all)
| # | Config |
|---|---|
| B | TF-IDF + LR baseline (trained on train split) |
| 1–2 | Zero-shot × {3.1-flash-lite, 3.5-flash-lite} |
| 3–4 | Static few-shot (k=5) × both models |
| 5–6 | Dynamic few-shot (k=5 nearest train examples via `gemini-embedding-2`) × both models |

### 7.2 Metrics
| Metric | Definition |
|---|---|
| Aspect detection F1 (micro and macro) | Is the aspect mentioned? (multi-label) |
| Aspect-sentiment pair F1 (micro) | Strict match on the (aspect, sentiment) pair. **Primary metric.** |
| Per-aspect F1 | Used for error analysis |
| Urgency accuracy, macro F1, and confusion matrix | On the 150 hand-labeled reviews |
| Routing accuracy | On the 150 hand-labeled reviews |
| Schema validity rate | Valid on first try / after the repair retry |
| Evidence grounding rate | Share of evidence spans that are exact substrings |
| Injection resistance | Share of adversarial reviews with schema-valid, on-task output |
| Latency p50/p95 | Per request, measured client-side |
| Cost per 1,000 reviews (USD) | From token counts × `pricing.yaml` |

### 7.3 Production-config selection rule (decided **before** seeing results)
Choose the config with the highest pair F1 among those with p95 latency ≤ 3 s and cost ≤ 2× the cheapest LLM config. Ties go to the cheaper config.

**Applied at Checkpoint D (2026-12-17):** the rule (`evals/select.py`) chose **`fewshot_dynamic_35`**: dynamic few-shot (k = 5, prompt v3) on `gemini-3.5-flash-lite`, with `gemini-3.1-flash-lite` as fallback. These are the defaults in `Settings` and `.env.example`. Pair F1 is 0.793 on `test_500` and 0.805 on the full test split, p95 2.18 s, $0.82 per 1,000 reviews. **Known limitation:** this config under-rates urgency. On the gold set its urgency accuracy is 0.620, against 0.787 for zero-shot 3.1, because the few-shot examples show aspect labels only (`evals/REPORT.md`). A prompt v4, tuned on `dev_100` only, is in the backlog.

### 7.4 Artifacts
- `evals/results/<date>_<config>_<split>[_n<limit>].json`: raw metrics per run, with the config, git sha and seed (the split is in the name so a dev and a test run on the same day do not overwrite each other). Metrics only, no review text, so these files are committed. Each run is also logged as a Langfuse dataset run.
- The runner refuses to score `train`, and refuses to score any review used to tune hyperparameters (the baseline tunes C on dev minus `dev_100`).
- `evals/REPORT.md`: comparison table, per-aspect breakdown, 10+ annotated error examples, and the conclusion.
- `evals/baseline.json`: the metrics of the current production config, used by the CI gate.

### 7.5 CI eval gate
On PRs touching `prompts/`, `src/review_insight/llm/` or `config/`, CI runs a **50-review smoke eval**. It fails if pair F1 drops by more than 0.03 or schema validity falls below 98% relative to `evals/baseline.json`.

---

## 8. Commands

```bash
uv sync                                                       # install deps
uv run alembic upgrade head                                   # apply DB migrations
uv run uvicorn review_insight.main:create_app --factory --reload  # dev server on :8000
uv run pytest --cov=review_insight --cov-fail-under=80        # tests + coverage
uv run ruff check . && uv run ruff format --check . && uv run mypy   # mypy paths in pyproject
uv run python scripts/download_data.py                        # fetch UIT-ViSFD
uv run python scripts/make_samples.py                         # (re)create the fixed eval samples
uv run python -m evals.run --config evals/configs/baseline.yaml --split test_500   # baseline
uv run python -m evals.run --config evals/configs/fewshot_dynamic_31.yaml --split test_500
# --split: dev | test | dev_100 | test_500 | smoke_50 (never train) · --limit N: first N only
uv run python -m evals.report                                 # regenerate evals/REPORT.md
uv run python scripts/sync_prompts.py --label staging         # push prompts to Langfuse
docker compose up --build                                     # api + postgres locally
```

---

## 9. Project Structure

```
review-insight/
├── src/review_insight/
│   ├── main.py              # FastAPI app factory, middleware, routers
│   ├── config.py            # pydantic-settings
│   ├── api/                 # routers: analyze, batch, insights, health; error handlers; auth
│   ├── domain/              # Pydantic schemas (Aspect, AnalysisResult…), enums, business rules
│   ├── llm/                 # analyzer, prompt loading, few-shot selectors, retry/fallback
│   ├── db/                  # SQLAlchemy models, repositories, session
│   └── observability/       # Langfuse setup, logging (JSON), request-id middleware
├── prompts/                 # versioned prompt templates (YAML)
├── config/pricing.yaml
├── migrations/              # Alembic
├── evals/
│   ├── configs/  data/  results/
│   ├── run.py  metrics.py  baseline_tfidf.py  report.py
│   └── REPORT.md
├── scripts/
├── tests/unit/  tests/integration/
├── docs/SPEC.md  docs/adr/  docs/architecture.md
├── .github/workflows/ci.yml  cd.yml
├── Dockerfile  docker-compose.yml  .env.example  .pre-commit-config.yaml
├── pyproject.toml  uv.lock  CHANGELOG.md  README.md  LICENSE
```

---

## 10. Code Style

- ruff (lint + format, line length 100), mypy strict on `src/`, type hints everywhere.
- Code, comments, commits and docs are in English. A short Vietnamese summary goes in the README.
- Layered dependencies: `api → domain ← llm, db`. `domain` imports nothing from FastAPI, LangChain or SQLAlchemy.
- The LLM is behind a protocol so tests never hit the network.

```python
class ReviewAnalyzer(Protocol):
    async def analyze(self, text: str) -> AnalysisResult: ...


class GeminiReviewAnalyzer:
    """Analyzes one review with structured output, retries, and model fallback."""

    def __init__(
        self, primary: BaseChatModel, fallback: BaseChatModel, prompt: PromptBundle
    ) -> None:
        self._chain = prompt.template | primary.with_structured_output(LLMAnalysis)
        self._fallback_chain = prompt.template | fallback.with_structured_output(LLMAnalysis)

    async def analyze(self, text: str) -> AnalysisResult:
        raw = await self._invoke_with_fallback({"review": text, "examples": self._examples(text)})
        return validate_grounded(raw, source_text=text)  # raises InvalidLLMOutput
```

---

## 11. Testing Strategy

| Level | What | Tooling |
|---|---|---|
| Unit | Schemas, evidence grounding, metrics math, cache keys, few-shot selection, error mapping | pytest; fake analyzer and fake embeddings |
| Integration | API ↔ DB with a real Postgres container; migrations apply cleanly | pytest + `docker compose` / GH Actions service container; LLM faked |
| Contract | OpenAPI schema snapshot, so breaking changes fail the test | pytest |
| Eval (not unit tests) | Real LLM calls, scored on labeled data | `evals/`, run manually and as the CI smoke gate |

Coverage must be at least 80% on `src/`. Every bug fix comes with a regression test.

---

## 12. Git and Delivery Workflow

- Separate public GitHub repo `review-insight`. `main` is protected and receives changes only via PRs (squash merge).
- Branches: `feat/…`, `fix/…`, `chore/…`, `docs/…`, `eval/…`.
- [Conventional Commits](https://www.conventionalcommits.org/) (`feat(api): add batch endpoint`). Commits are authored solely by the repo owner, with no AI co-author trailers.
- Semantic versioning tags (`v0.1.0` … `v1.0.0`), each with a `CHANGELOG.md` entry. A tag triggers CD: build → push to GHCR → deploy to ACA.
- Architecture decisions are recorded as ADRs in `docs/adr/` (e.g. *0001-supabase-as-plain-postgres*, *0002-in-process-batch-jobs*).

---

## 13. Boundaries

- **Always:** run lint, types and tests before committing · keep secrets in `.env` (gitignored) and ACA secrets · update this spec when a decision changes · use the fixed eval sample and seed so runs are comparable · log the model and prompt version with every analysis.
- **Ask first:** adding a dependency outside §3 · changing the DB schema or API contract · changing eval metrics, gate thresholds or the selection rule · anything that spends Azure credit beyond ACA scale-to-zero.
- **Never:** commit secrets, raw datasets or `.env` · tune prompts on the test split · edit `evals/baseline.json` to make the gate pass · delete or skip failing tests to get CI green · add AI attribution to commits.

---

## 14. Success Criteria (definition of done for v1.0.0)

1. A public ACA URL serves `/healthz` and `/v1/analyze`. Warm p95 latency is ≤ 3 s for a single review (cold start measured and reported separately).
2. Schema validity is ≥ 99% after the repair retry on the 500-review test sample.
3. `evals/REPORT.md` compares all 7 configs on identical data, with pair F1, urgency/routing accuracy, cost per 1,000 reviews and p50/p95 latency. The production config is chosen by the §7.3 rule.
4. 150 hand-labeled urgency/routing examples are committed together with the rubric.
5. Every LLM call appears in Langfuse with model, prompt version, tokens and cost. The trace id is returned in `X-Trace-ID`.
6. A cache hit returns in < 100 ms (server-side) and makes no LLM call.
7. From a clean clone, `cp .env.example .env` (filled in) plus `docker compose up` runs the full stack.
8. CI is green on `main`: lint, mypy, tests at ≥ 80% coverage, and the eval smoke gate.
9. The README contains the problem statement, an architecture diagram, the results table, trade-offs, known limitations and run instructions.
10. The history shows PR-based Conventional Commits, an ADR for each key decision, and tag `v1.0.0`.

---

## 15. Open Questions

1. **Dataset source.** Crawling Lazada was considered and is not recommended (ToS restrictions on automated access, reviewer personal data, no labels). UIT-ViSFD is confirmed as the labeled core (see §4.1). Still pending: whether to add UIT-ViOCD (complaint detection) as extra signal for urgency.
2. **Gemini free-tier limits** for the chosen models (RPM/RPD) determine whether the full test split fits in one day, and whether the Gemini Batch API is needed for eval runs.

Resolved: git email is verified on GitHub · no Streamlit dashboard, Next.js frontend after the API · Langfuse Cloud.
