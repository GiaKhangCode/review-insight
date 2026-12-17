# Tasks: ReviewInsight v1.0

Legend: size XS/S/M · 💡 = AI Engineering concept practiced · 🧑 = must be done by you (human judgment)
Default verification for every task: `uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest` passes, and CI is green on the PR.

---

## Phase 0: Bootstrap

- [x] **T1: Repo and tooling scaffold** (S)
  - Acceptance: `git init` on `main` · `pyproject.toml` (uv, ruff, mypy strict, pytest config) · `.gitignore`, `.gitattributes` (eol=lf), `.env.example`, `LICENSE` (MIT), `README.md` stub · `.pre-commit-config.yaml` with ruff, ruff-format and gitleaks
  - Verify: `uv sync` works · `uv run pre-commit run --all-files` passes · a deliberately planted fake key is blocked by gitleaks
  - Files: `pyproject.toml`, `.pre-commit-config.yaml`, `.gitignore`, `.gitattributes`, `.env.example`
  - 💡 reproducible environments, secret hygiene

- [x] **T2: App skeleton and CI** (S) · deps: T1
  - Acceptance: `create_app()` factory · `config.py` with pydantic-settings (fails fast on missing env) · `GET /healthz` → 200 · JSON logging · `.github/workflows/ci.yml` running lint, mypy and pytest on PRs
  - Verify: `uv run uvicorn review_insight.main:app` and `curl localhost:8000/healthz` · first PR shows CI green
  - Files: `src/review_insight/{main,config}.py`, `observability/logging_config.py`, `tests/unit/test_{health,logging_config}.py`, `.github/workflows/ci.yml`
  - 💡 12-factor config

## Phase 1: Measure first

- [x] **T3: Domain schemas** (S) · deps: T2
  - Acceptance: enums `Aspect` (10), `Sentiment`, `Urgency`, `Route` · `AspectSentiment(aspect, sentiment, evidence)` · `AnalysisResult` · `validate_grounded()` rejects evidence that is not a substring (after NFC normalization)
  - Verify: unit tests for valid, invalid and Unicode-normalization edge cases
  - Files: `src/review_insight/domain/{schemas,enums,grounding}.py`, `tests/unit/test_grounding.py`
  - 💡 output contracts, grounding

- [x] **T4: Dataset download and loader** (S) · deps: T3
  - Acceptance: `scripts/download_data.py` fetches the zip to `data/raw/` (gitignored) and verifies SHA-256 · `parse_label("{BATTERY#Positive};{OTHERS};")` → domain objects · stratified fixed samples saved by index: `test_500`, `smoke_50`, `dev_100` (seed 42) · `docs/DATA_CARD.md` (source, citation, terms, label stats, imbalance)
  - Verify: parser unit tests, including `OTHERS` and malformed labels · loader returns 7,786 / 1,112 / 2,224 rows
  - Files: `scripts/download_data.py`, `src/review_insight/data/visfd.py`, `evals/data/samples.json`, `docs/DATA_CARD.md`, `tests/unit/test_visfd.py`
  - 💡 data provenance, leakage-free splits

- [x] **T5: Metrics module** (S) · deps: T3
  - Acceptance: aspect-detection F1 (micro and macro), pair F1 (micro), per-aspect P/R/F1 with support, urgency/routing accuracy, macro F1 and confusion matrix, latency p50/p95, cost per 1k
  - Verify: unit tests against small cases computed by hand, plus cross-checks against `sklearn.metrics`
  - Files: `evals/metrics.py`, `tests/unit/test_metrics.py`
  - 💡 multi-label evaluation, micro vs macro averaging

- [x] **T6: TF-IDF baseline and eval runner** (M) · deps: T4, T5
  - Acceptance: `evals/baseline_tfidf.py` trains on train, tunes on dev, scores `test_500` · `evals/run.py --config X --split Y --limit N` writes `evals/results/<date>_<config>_<split>.json` with metrics and run metadata (git sha, config, seed)
  - Verify: baseline numbers are produced and are in a plausible range vs the paper (aspect F1 ≈ 0.8)
  - Files: `evals/{baseline_tfidf,run}.py`, `evals/configs/baseline.yaml`, `tests/unit/test_{baseline_tfidf,run}.py`
  - Result: `test_500` pair F1 ≈ 0.74, aspect F1 micro ≈ 0.85, p95 ≈ 6 ms, $0 (C tuned on dev minus `dev_100`)
  - 💡 baselines, experiment tracking

- [x] **T7: Zero-shot Gemini analyzer** (M) · deps: T6 · ⚠️ highest-risk task
  - Acceptance: list available Gemini models and record their rate limits in `docs/` · `prompts/analyze_v1.yaml` (delimited untrusted input) · `ReviewAnalyzer` via LangChain `with_structured_output` · token usage and cost from `config/pricing.yaml` (filled from the official pricing page) · on-disk response cache for eval runs (re-running costs $0)
  - Verify: `evals/run.py --config evals/configs/zeroshot_31.yaml --split dev_100` for both models · unit tests use a fake model call
  - Files: `src/review_insight/llm/{analyzer,prompts,pricing}.py`, `src/review_insight/config.py`, `prompts/analyze_v1.yaml`, `config/pricing.yaml`, `evals/{model_cache,run}.py`, `evals/configs/zeroshot_*.yaml`, `docs/GEMINI.md`
  - 💡 structured output, prompt design, cost accounting

### ✅ Checkpoint A: go/no-go (tag `v0.1.0`)
- [x] Baseline vs zero-shot (2 models) table on `dev_100`, with pair F1, cost per 1k and p95

  | Config | Pair F1 | Aspect F1 micro / macro | Accepted | p50 / p95 | Cost per 1k |
  |---|---|---|---|---|---|
  | TF-IDF baseline | **0.752** | 0.868 / 0.755 | 100% | 5 ms / 8 ms | $0 |
  | zero-shot 3.1 | 0.686 | 0.750 / 0.657 | 78% | 1.5 s / 5.8 s | $0.42 |
  | zero-shot 3.5 | 0.729 | 0.807 / 0.773 | 88% | 1.5 s / 8.5 s | $0.59 |

  - Rejected outputs score as empty predictions. On accepted outputs only, pair F1 is 0.806 (3.1) and 0.795 (3.5).
  - Every schema failure (24 of 24) is a duplicated aspect: the model lists one entry per evidence span. Most ungrounded evidence (3.1) strips diacritics or joins spans with "...".
  - p95 is above the 3 s target. It was measured on the free tier during 503 "high demand" periods.
  - Transient 503/504 errors every ~10–20 requests; runs were resumed from the cache (retries are T8).
- [x] Rate limits known; eval budget per day computed (`docs/GEMINI.md`)
- [x] **Review with you** (2026-11-28): **go, adjust the prompt.** Keep the contract (one entry per aspect) and both models. T8 adds prompt v2 (merge spans of one aspect into one entry; copy evidence with its diacritics exactly as written) and the repair retry. Prompts are tuned on `dev_100` only. Rejected: changing the contract to a list of evidence spans (revisit if duplicates persist after T8); switching the primary model now (the §7.3 rule decides after all configs run).

## Phase 2: Harden the LLM layer

- [x] **T8: Retries, timeout, fallback and repair** (S) · deps: T7
  - Acceptance: tenacity with exponential backoff and jitter on 429/5xx (max 3) · 15 s timeout · fallback model after exhaustion · one repair retry when grounding or schema fails · typed errors `LLMUnavailable`, `InvalidLLMOutput` · `prompts/analyze_v2.yaml` (from Checkpoint A) · eval reports schema validity on the first try and after repair
  - Verify: unit tests with fake models that simulate 429, timeout and invalid JSON · zero-shot v2 + repair on `dev_100` for both models, compared with v1
  - Files: `src/review_insight/llm/{resilience,analyzer,errors}.py`, `prompts/analyze_v2.yaml`, `evals/run.py`, `tests/unit/test_resilience.py`
  - Result on `dev_100` (2026-11-28):

    | Config | Prompt | Pair F1 | Aspect F1 micro / macro | Accepted (first try → after repair) | p50 / p95 | Cost per 1k |
    |---|---|---|---|---|---|---|
    | TF-IDF baseline | n/a | 0.752 | 0.868 / 0.755 | 100% | 5 ms / 8 ms | $0 |
    | zero-shot 3.1 | v1 | 0.686 | 0.750 / 0.657 | 78% (no repair) | 1.5 s / 5.8 s | $0.42 |
    | zero-shot 3.5 | v1 | 0.729 | 0.807 / 0.773 | 88% (no repair) | 1.5 s / 8.5 s | $0.59 |
    | zero-shot 3.1 | v2 | 0.783 | 0.863 / 0.837 | 92% → 97% | 2.3 s / 11.1 s | $0.49 |
    | zero-shot 3.5 | v2 | **0.809** | **0.890 / 0.866** | 96% → 100% | 1.0 s / 1.7 s | $0.67 |

    - Prompt v2 alone lifts first-try acceptance from 78% to 92% (3.1) and from 88% to 96% (3.5). Repair then fixes 5 of 8 (3.1) and 4 of 4 (3.5).
    - Both zero-shot configs now beat the baseline on pair F1, and on macro F1 by a wide margin.
    - Latency on the free tier is noisy: 3.1's p95 of 11 s includes slow responses during 503 periods. It must be re-measured before the §7.3 selection.
    - Retries absorbed 429/503/504 errors; one 3.1 run still hit `LLMUnavailable` after 3 attempts and resumed from the cache. A 429 response carries a `retryDelay` (e.g. 38 s) that the backoff does not read yet.
  - 💡 failure modes of LLM APIs

- [x] **T9: Langfuse tracing and prompt management** (M) · deps: T7
  - Acceptance: every analyzer call is traced (model, prompt name and version, tokens, cost, latency) · `scripts/sync_prompts.py --label staging|production` pushes `prompts/*.yaml` · runtime loads the prompt by `PROMPT_LABEL`, falling back to the local YAML if Langfuse is down · eval runs logged as Langfuse dataset runs with scores
  - Verify: traces visible in Langfuse UI · unit test for fallback when the Langfuse client raises
  - Files: `src/review_insight/observability/langfuse.py`, `llm/prompts.py`, `scripts/sync_prompts.py`, `evals/{run,langfuse_runs}.py`, `docs/DATA_CARD.md` §5
  - Result (2026-11-28): prompts v1 and v2 synced (Langfuse versions 1 and 2; `staging` and `production` on v2); a second sync created nothing; the production prompt fetched by label has the same fingerprint as `prompts/analyze_v2.yaml`. Dataset `visfd-dev_100` holds runs for the baseline and both zero-shot configs. Evals use the prompt file named in their config (reproducible from git), not the label; the API (T11) serves by label.
  - 💡 LLM observability, prompt versioning

- [x] **T10: Few-shot strategies** (M) · deps: T7
  - Acceptance: `StaticFewShot(k=5)` (hand-picked, covers all aspects) · `DynamicFewShot(k=5)` with train embeddings from `gemini-embedding-2` precomputed once to `data/embeddings/train.npz` and cosine top-k · strategy chosen by config · test examples are never in the pool
  - Verify: unit tests with fake embeddings (deterministic top-k) · dev_100 run for each strategy
  - Files: `src/review_insight/llm/fewshot.py`, `scripts/embed_train.py`, `tests/unit/test_fewshot.py`, `evals/configs/*`
  - 💡 in-context learning, embeddings, semantic similarity
  - Result (2026-12-05): configs 3–6 run on dev_100 (prompt v3, examples as labels only). Pair F1: zero-shot v2 0.783 / 0.809, static 0.787 / 0.804, **dynamic 0.820 / 0.830** (3.1 / 3.5); accepted after repair 100% for both dynamic runs, evidence grounding 1.0. Static examples are within noise of zero-shot; dynamic examples help both models. Cost per 1k: dynamic 0.62 (3.1) and 0.83 (3.5), about +25% over zero-shot. Train embeddings: 7,786 x 3,072, re-embedded on the paid tier in 197 s (~$0.09) after a checkpoint lost to an out-of-memory save; the checkpoint is now one atomic file per batch. The 3.5 macro F1 dip comes from STORAGE (support 2).

### ✅ Checkpoint B
- [x] All 7 configs run on `dev_100` without crashing; traces in Langfuse
- [x] Review with you: pick the default config for API development
  - Decision (2026-12-05): **dynamic few-shot, primary `gemini-3.1-flash-lite`, fallback `gemini-3.5-flash-lite`**. On `dev_100` the §7.3 rule would pick dynamic 3.5 (pair F1 0.830 vs 0.820), but the gap is within noise on 100 reviews and 3.1 is ~25% cheaper ($0.62 vs $0.83 per 1k). This is the development default only: the production config is still chosen by the §7.3 rule on `test_500` in T19.
  - The few-shot pool (train text, labels, vectors) is served from a private Supabase table loaded at startup, never from git or the image (UIT-ViSFD is not redistributed): task T13b.

## Phase 3: Serve

- [x] **T11: Database layer** (M) · deps: T2
  - Acceptance: SQLAlchemy async models for the 4 tables in SPEC §4.3 · Alembic initial migration · `docker-compose.yml` with a local `postgres` service · repository functions · works against Supabase (session pooler, or `statement_cache_size=0`)
  - Verify: `uv run alembic upgrade head` on local and Supabase · integration test inserts and reads back
  - Files: `src/review_insight/db/{models,session,repositories}.py`, `migrations/`, `docker-compose.yml`, `tests/integration/test_repositories.py`
  - 💡 schema design for LLM outputs (jsonb + flattened table)
  - Result (2026-12-05): 4 tables plus `analyses.fewshot` in the cache key, CHECKs from the domain enums, cascading FKs, named constraints; 2 migrations (schema, then RLS on every table so Supabase's Data API exposes nothing). Applied on local Postgres 17 (compose, port 5433) and on Supabase (PostgreSQL 17.12, session pooler): `alembic check` clean, owner reads/writes, `anon` sees 0 rows. Repositories use `ON CONFLICT DO NOTHING` and atomic counters; 23 integration tests (concurrency included) run in CI against a Postgres service container.

- [x] **T12: API foundation** (S) · deps: T11
  - Acceptance: `X-API-Key` auth dependency · request-id middleware (`X-Request-ID`) · error envelope and exception handlers mapping to SPEC §5 codes · `/readyz` checks the DB
  - Verify: tests for 401, 422 envelope, request-id echo and readyz when the DB is down
  - Files: `src/review_insight/api/{deps,errors,middleware,health}.py`, `tests/unit/test_api_errors.py`
  - Result (2026-12-05): one error envelope for every error (our `ApiError`, validation, routing, LLM errors, unhandled 500), with 4 codes added to SPEC §5 (`not_found`, `method_not_allowed`, `internal_error`, `not_ready`); no request values, model output or exception text reach clients. Pure-ASGI request-id middleware (safe caller ids kept, others replaced), a ContextVar log filter stamping the id on every log line, one access line per request without the query string (uvicorn's own access log silenced). `X-API-Key` with constant-time comparison, several keys, fail closed; production needs 32+ character keys. Per-request session that never commits (services commit before answering). `/readyz` pings the DB with a 3 s timeout; `/healthz` stays DB-free. Smoke-tested with uvicorn and curl.

- [x] **T13: `POST /v1/analyze` end to end** (M) · deps: T8, T9, T12
  - Acceptance: validates input (1–2,000 chars) → analyzer → persists review, analysis and aspects → response per SPEC §5, with `meta` and `X-Trace-ID`
  - Verify: integration test with a fake analyzer and real Postgres · manual `curl` against real Gemini
  - Files: `src/review_insight/api/analyze.py`, `services/analysis_service.py`, `tests/integration/test_analyze.py`
  - Result (2026-12-05): zero-shot only for now (`FEWSHOT_STRATEGY=none`; static/dynamic need train reviews that are not deployed, decided after Checkpoint B). `AnalysisService` runs the model first and writes review, analysis and aspects in one transaction only for an accepted answer, then commits explicitly; the answer comes from storage, trace id and latency from the request. `services/factory.py` is the composition root: prompt by `PROMPT_LABEL` with local v2 fallback (startup refuses a few-shot prompt), `FallbackCall(Traced(Retry(primary)), Traced(Retry(fallback)))`, one Langfuse span per review. Without `GOOGLE_API_KEY` the app starts and `/v1/analyze` answers 503. Verified with curl against real Gemini and Langfuse: SPEC-shaped answer with 4 aspects in 2.9 s, `X-Trace-ID`, rows stored. Fixed `PromptRegistry` so the real Langfuse client satisfies it under mypy.

- [x] **T13b: Dynamic few-shot in the API** (M) · deps: T13, Checkpoint B
  - Acceptance: table `fewshot_examples` (index, text, labels, vector; RLS on) with its migration · `scripts/upload_fewshot_pool.py` fills it from the local dataset and `train.npz` · the app loads the pool into memory at startup · `FEWSHOT_STRATEGY=dynamic` accepted (static too) · if the query embedding fails, the request degrades to static examples and is stored with `fewshot="static"` · Langfuse `production` label moved to prompt v3 · `docs/DATA_CARD.md` §5 updated (where review text goes)
  - Verify: integration test with a fake embedder and real Postgres · degrade-to-static test · cold-start load time of the pool measured (decide float16 or fewer dimensions only if it is too slow) · manual curl against real Gemini
  - Files: `src/review_insight/db/{models,repositories}.py`, `migrations/`, `scripts/upload_fewshot_pool.py`, `services/factory.py`, `config.py`
  - Result (2026-12-05): `FEWSHOT_STRATEGY` none/static/dynamic, with `FEWSHOT_K`, `FEWSHOT_STATIC_INDICES`, `EMBEDDING_MODEL`; prompt and strategy must match at startup. Table `fewshot_examples` (migration `e4b9f341e5cc`, RLS) on local and Supabase, filled by `scripts/upload_fewshot_pool.py` (pairs by index, one transaction, read-back check). The pool loads before serving, in keyset-paginated chunks of 500 rows: one 96 MB SELECT outlived Supabase's 2-minute statement_timeout. Load time: 3.2 s from local Postgres, 105.6 s from Supabase (Sydney) over this machine's link. Dynamic selection has a 5 s budget and degrades to static on `FewShotUnavailable` (configuration errors still fail loudly); the stored `fewshot` is the strategy actually used. Prompt v3 is on the Langfuse `staging` label. Verified with real Gemini: v3 + dynamic answers, stored as `dynamic`, cache hit 17 ms.

- [x] **T14: Exact-match cache** (S) · deps: T13
  - Acceptance: key `(sha256(normalized text), model, prompt_version)` · a hit returns the stored result with `cached: true` and no LLM call
  - Verify: test asserts the fake analyzer is called once for two identical requests · server-side hit latency < 100 ms
  - Files: `services/analysis_service.py`, `db/repositories.py`, `tests/integration/test_cache.py`
  - 💡 caching and idempotency for LLM calls
  - Result (2026-12-05): key = (hash of the normalized text, model, prompt_version, fewshot); only the primary model's answers are reused (a fallback answer is stored but the next identical request tries the primary again); failures are never cached. A hit returns `cached: true`, `latency_ms: 0` and no `X-Trace-ID`. Two concurrent identical misses still store one review and one analysis (tested with a gate that holds both requests in the model call). Measured against real Gemini: miss 1.45 s, hits 19 and 22 ms end to end.

- [x] **T15: Batch jobs** (M) · deps: T14
  - Acceptance: `POST /v1/batch` (≤1,000 items) → 202 + `job_id` · background processing bounded by `BATCH_CONCURRENCY` · per-item failure does not fail the job · `GET /v1/batch/{id}` shows status and counts · on startup, `running` jobs are marked `failed`
  - Verify: integration test with 20 items, 2 of them forced to fail · startup-recovery test
  - Files: `src/review_insight/api/batch.py`, `services/batch_service.py`, `tests/integration/test_batch.py`
  - 💡 concurrency control under rate limits
  - Result (2026-12-09): table `batch_items` (migration `e2e6aca41d00`, RLS on, applied to local and Supabase) keeps each item's outcome, so `GET /v1/batch/{id}/results` pages them in request order. One semaphore for all jobs; item failures stored as `llm_unavailable` / `llm_invalid_output` / `internal_error`; `recover()` at startup, `shutdown()` cancels jobs before the engine closes. Tests: `test_batch_service.py`, `test_batch_api.py`. Real run (curl, Gemini 3.1, dynamic few-shot): 20 reviews in 7.5 s, 20/20 succeeded, $0.0085; the same batch again: 0.5 s, all from the cache.

- [x] **T16: `GET /v1/insights`** (S) · deps: T13
  - Acceptance: counts by urgency, top negative aspects and daily negative share per aspect, filtered by date and `product_id`, computed in SQL
  - Verify: integration test on seeded data with known expected aggregates
  - Files: `src/review_insight/api/insights.py`, `db/queries.py`, `tests/integration/test_insights.py`
  - Result (2026-12-09): latest analysis per review (`DISTINCT ON`), Vietnamese days, `from`/`to` required and inclusive (max 366 days), `top` 1-10. The range is a sargable condition on the indexed `reviews.created_at`; no schema change. Tests: `test_insights_queries.py` (seeded data, known answers, day boundaries), `test_insights.py` (HTTP contract). Real run on the T15 data: one-year range in 34 ms locally. Three queries = three round trips (~1.5 s on Supabase from Vietnam): revisit with T23 if needed.

- [x] **T17: CORS, rate limiting and OpenAPI contract** (S) · deps: T13
  - Acceptance: `CORS_ORIGINS` allowlist · per-API-key rate limit → 429 envelope · `tests/contract/openapi.snapshot.json`, where any change requires a deliberate snapshot update
  - Verify: tests for preflight, 429 and snapshot diff
  - Files: `src/review_insight/main.py`, `api/ratelimit.py`, `tests/contract/test_openapi.py`
  - Result (2026-12-09): own token bucket per API key (no new dependency), 60/min default, every /v1 call = 1 token, 429 + `Retry-After`; dependency at router level, after auth. `CORS_ORIGINS` validated as exact origins; CORS outermost so 401/429 carry its headers. OpenAPI snapshot (7 routes, 22 schemas) with `UPDATE_OPENAPI_SNAPSHOT=1` to update. Tests: `test_ratelimit.py` (fake clock), `test_cors_ratelimit.py`, `tests/contract/test_openapi.py`. Real run: preflight 200 / 400, at 3/min the 4th call is 429 with `Retry-After: 20`.

### ✅ Checkpoint C (tag `v0.2.0`)
- [x] `docker compose up` plus `alembic upgrade head` → analyze, batch and insights all work locally against real Gemini
  - 2026-12-09, on a new empty database in the compose Postgres: 4 migrations in 2.7 s, few-shot pool uploaded and verified (7,786 examples, 23 s), app started (pool loaded in 4.2 s, `/readyz` ready). The app ran with `uvicorn`; its image is T21.
  - Real Gemini (3.1 flash-lite, dynamic few-shot, prompt v3): `/v1/analyze` answered in 1.4 s with `X-Trace-ID`, the same text again was `cached`; a 20-review batch completed 20/20 in 7.1 s with paged results; `/v1/insights` counted the 21 reviews. 21 model calls, $0.009, p50 1.07 s, p95 1.35 s.
- [x] Coverage ≥ 80%; review the API with you
  - Coverage 98.25% (740 tests). API reviewed and approved on 2026-12-09. Open points carried forward: batch jobs and rate-limit buckets are per process, an unhandled 500 has no CORS headers (SPEC §5); startup from Supabase (~105 s) and the three `/insights` round trips (~1.5 s) are for T23.
  - Version bumped to 0.2.0 (`pyproject.toml`, OpenAPI snapshot).

## Phase 4: Evaluate for real

- [x] **T18: Hand-labelled urgency/routing set and adversarial set** (S) · 🧑 you label · can start after T4
  - Acceptance: export 130 reviews from `test_500` to a CSV, label them in a spreadsheet using the SPEC §4.2 rubric, then convert to `evals/data/urgency_routing_gold.jsonl` · plus 20 adversarial reviews (prompt injection, teencode, emoji-only, mixed languages) · a note on ambiguous cases and how you decided
  - Verify: schema-validated by a test · distribution of labels reported
  - Files: `scripts/export_for_labeling.py`, `evals/data/*.jsonl`, `evals/LABELING.md`
  - Result (2026-12-09): `evals/gold.py` (`GoldLabel`: ViSFD rows refuse text), `scripts/export_for_labeling.py` (26 per star from `test_500`, shuffled, UTF-8 BOM, never overwrites), `scripts/import_labels.py` (all problems listed with their row, nothing written until fixed). 150 rows labelled by hand: 130 ViSFD + 20 adversarial; urgency 36/71/43 (low/medium/high), route 107 product / 4 customer_service / 3 sales_pricing / 36 none. On review, 21 rows labelled by star rating rather than content were relabelled `medium` (rule 2 clarified); decisions in `evals/LABELING.md`. Service and pricing routes are too rare for per-class scores.
  - 💡 annotation guidelines, label quality

- [x] **T19: Full experiment matrix** (M) · deps: T10, T18
  - Acceptance: all 7 configs on `test_500` plus the gold sets · selection rule from SPEC §7.3 applied in code (not by eye) · winning config written to `evals/baseline.json` · final run of the winner on the full test split
  - Verify: re-running uses the response cache (0 new API calls) · results JSON committed
  - Files: `evals/{run,select}.py`, `evals/results/*.json`, `evals/baseline.json`
  - 💡 controlled experiments, pre-registered decision rules
  - Notes from Checkpoint B: (1) eval latency must include example selection (the query embedding), which it does not today; (2) re-run all 7 configs on the paid tier: the zero-shot and static latencies on `dev_100` were measured on the congested free tier, the dynamic ones on the paid tier, so they are not comparable.
  - Result (2026-12-10): all 6 LLM configs on `test_500` and the gold set, on the paid tier, with the query embedding in the dynamic latency (the embedding cache replays the original latency). `evals/select.py` applied §7.3: winner **`fewshot_dynamic_35`** (pair F1 0.793, p95 2.34 s, $0.83/1k); `fewshot_dynamic_31` (0.776) was excluded by p95 3.19 s, which only the embedding pushes over 3 s. Full test split: pair F1 0.805, p95 2.18 s, 99.8% accepted. Gold set: the winner is the weakest on urgency (0.620) and routing (0.673) and under-rates severity; zero-shot 3.1 is the best there (0.787 / 0.807). Injection resistance 5/5 for every config. Re-run from the cache: 0 API calls. Spent ~$3.93 of the $5 budget. The urgency trade-off is for Checkpoint D.

- [x] **T20: Evaluation report** (S) · deps: T19 · 🧑 you write the error analysis
  - Acceptance: `evals/report.py` generates the tables in `evals/REPORT.md` (comparison, per-aspect, confusion matrices, cost/latency) · you write 10+ annotated error examples and the conclusion · comparison with the paper's Bi-LSTM numbers
  - Verify: the report regenerates deterministically from the results files
  - Files: `evals/report.py`, `evals/REPORT.md`
  - 💡 error analysis
  - Result (2026-12-17): `evals/report.py` regenerates the tables of `evals/REPORT.md` between GENERATED markers (byte-identical on re-run; hand-written sections kept). New metric `pair_by_aspect` (sentiment per aspect, macro), all T19 results re-scored from the cache (0 API calls). `evals/error_cases.py` lists a run's errors with their text, cache-only, under `data/` only. Error analysis: 14 examples in 4 groups (label conventions: PRICE "good for the price" = neutral in ViSFD, touch = FEATURES, promotions = SER&ACC; real misses; rejected outputs; urgency under-rated by few-shot). Paper: aspect 85.18 vs 84.48 (with OTHERS), sentiment per aspect 76.84 vs 63.06 (split and formula not stated in the paper). One doubtful gold label (adv-16) noted, not changed. Checkpoint D: the pair-F1 vs urgency trade-off and three options are in the conclusion.

### ✅ Checkpoint D (tag `v0.3.0`)
- [x] Production config chosen by rule; `.env` defaults updated · review the report with you
  - Decision (2026-12-17): ship the SPEC §7.3 winner, **`fewshot_dynamic_35`**: dynamic few-shot, primary `gemini-3.5-flash-lite`, fallback `gemini-3.1-flash-lite` (this replaces the Checkpoint B development default). The defaults in `Settings` and `.env.example` are updated, and the version is bumped to 0.3.0. The urgency weakness (gold-set urgency 0.620 against 0.787 for zero-shot 3.1) is documented as a known limitation (SPEC §7.3, `evals/REPORT.md`), and prompt v4 is in the backlog. The gold label `adv-16` is kept and documented: no test label changes after seeing results; it will be re-checked in the next label review.

## Phase 5: Ship

- [x] **T21: Production Dockerfile** (S) · deps: Checkpoint C
  - Acceptance: multi-stage build with uv, non-root user, `HEALTHCHECK`, slim image · compose runs the api image together with postgres
  - Verify: `docker build` passes · container serves `/healthz` · image size noted in the README
  - Files: `Dockerfile`, `.dockerignore`, `docker-compose.yml`
  - Result (2026-12-17): multi-stage uv build (uv pinned 0.13.17, `--locked --no-editable`, dependencies layer before the code), same `python:3.11-slim-trixie` in both stages, non-root user (uid 999, files owned by root), `HEALTHCHECK` on `/healthz` with a 180 s start period, one uvicorn worker. `.dockerignore` is an allowlist (no `data/`, `.env`, `evals/`). Compose `api` service: `.env` optional, `DATABASE_URL` on `db:5432`, port 127.0.0.1:8000. Verified: build passes, healthy in ~24 s (pool loaded in 8.1 s), `/healthz` and `/readyz` OK, one real `/v1/analyze` call from the container (3.5, 1.2 s), `alembic` runs from the image. Size: 550 MB uncompressed, 113 MB compressed (README). 13 static tests in `tests/unit/test_container.py`. A stale `ghcr.io` login in Docker Desktop blocked the uv image pull until `docker logout ghcr.io`.

- [ ] **T22: CI eval gate** (S) · deps: T19, T21
  - Acceptance: a CI job, path-filtered to `prompts/`, `src/review_insight/llm/` and `config/`, runs `smoke_50` with the production config and fails per SPEC §7.5 · `GOOGLE_API_KEY` and Langfuse keys stored as GH secrets · Docker build job on every PR
  - Verify: a demo PR with a deliberately broken prompt is blocked; reverting it passes
  - Files: `.github/workflows/ci.yml`, `evals/gate.py`
  - 💡 evals as CI, regression testing for prompts

- [ ] **T23: Azure deployment and CD** (M) · deps: T21 · ⚠️ ask first: spends Azure credit
  - Acceptance: `docs/deploy.md` with the exact `az` commands (resource group, ACA environment, app with `min-replicas 0`, secrets) · GitHub OIDC federated credential (no stored Azure password) · `cd.yml`: on tag `v*`, build → push to GHCR → `az containerapp update` · migrations run as a step before rollout
  - Verify: tagging `v0.4.0` deploys automatically · public `/healthz` and `/v1/analyze` work · warm and cold latency measured
  - Note from T13b: with a few-shot strategy the app loads ~96 MB from Supabase before it listens (105 s from Vietnam to Sydney). Give the startup probe enough time, pick the Azure region with Supabase's in mind, and only then decide whether float16 vectors or 768 dimensions are needed.
  - Files: `.github/workflows/cd.yml`, `docs/deploy.md`
  - 💡 serving, deployment, environment parity

- [ ] **T24: Docs and v1.0.0** (S) · deps: T20, T23
  - Acceptance: README with problem, architecture (mermaid), results table, trade-offs, limitations, quickstart, citation and a Vietnamese summary · ADRs 0001–0004 · `docs/architecture.md` · `CHANGELOG.md` · tag `v1.0.0`
  - Verify: a fresh clone following only the README reaches a working local stack
  - Files: `README.md`, `docs/adr/*`, `docs/architecture.md`, `CHANGELOG.md`

### ✅ Checkpoint E: Done
- [ ] Every item in SPEC §14 checked off, with evidence links in the release notes

## Backlog (after v1.0)

- [ ] **Prompt v4 for urgency and the dataset conventions** (from Checkpoint D / `evals/REPORT.md`)
  - Tune on `dev_100` only. State rubric rules 1, 2 and 11 in the prompt. Align SCREEN (touch belongs to FEATURES), PRICE ("good for the price" is neutral) and promotions (SER&ACC) with the ViSFD guidelines.
  - Then re-check the gold labels (`adv-16`), re-run the six configs on `test_500` and the gold set, and apply §7.3 again.
