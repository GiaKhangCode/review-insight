# Gemini models, pricing and limits

Facts the LLM configs depend on, recorded on **2026-11-21**. Check them again before any
cost claim in the README, because Google changes prices and free-tier quotas without notice.

## 1. Models available to the project key

From `client.models.list()` (google-genai SDK):

| Model | Role (SPEC §3) | Input limit | Output limit |
|---|---|---|---|
| `gemini-3.5-flash-lite` | `PRIMARY_MODEL` (since Checkpoint D) | 1,048,576 | 65,536 |
| `gemini-3.1-flash-lite` | `FALLBACK_MODEL` (primary until Checkpoint D) | 1,048,576 | 65,536 |
| `gemini-embedding-2` | dynamic few-shot retrieval (T10) | 8,192 | n/a |

A review is roughly 50–200 tokens, so context size is not a constraint.

## 2. Pricing (Standard paid tier, USD per 1M tokens)

Source: <https://ai.google.dev/gemini-api/docs/pricing> (redirects to
`aistudio.google.com/docs/pricing`). Machine-readable copy: `config/pricing.yaml`.

| Model | Input (text) | Output, including thinking tokens |
|---|---|---|
| `gemini-3.1-flash-lite` | $0.25 | $1.50 |
| `gemini-3.5-flash-lite` | $0.30 | $2.50 |
| `gemini-embedding-2` | $0.20 (Batch API: $0.10) | n/a |

- Output dominates the cost: 3.5 costs about 1.7× as much as 3.1 per output token.
- **Thinking tokens are billed as output.** Their count is recorded per call, so it can be
  limited if it turns out to drive cost.
- The embedding price was verified verbatim on 2026-12-05. Embedding the whole train
  split (~372K tokens) costs about $0.08.
- **Reported costs use paid-tier prices**, also from before billing was enabled: the goal
  is the cost of running this in production.
- On the paid tier Google does not use prompts and responses to improve its products
  ("Used to improve our products": free tier Yes, paid tier No).

## 3. Rate limits (this project, from AI Studio)

**Billing was enabled on 2026-12-05 (paid tier 1).** Every Gemini call is billed from then
on, evals included. Paid tier 1 limits:

| Model | RPM | TPM | RPD |
|---|---|---|---|
| `gemini-3.1-flash-lite` | 4,000 | 4,000,000 | 150,000 |
| `gemini-3.5-flash-lite` | 4,000 | 4,000,000 | 150,000 |
| `gemini-embedding-2` | 3,000 | 1,000,000 | unlimited |

Free tier limits, which shaped the code and the budget below:

The docs state that limits "depend on a variety of factors (such as your usage tier) and can
be viewed in Google AI Studio". They apply **per project** (not per key), each model has its
own quota, and RPD resets at **midnight Pacific time**.

| Model | RPM | TPM | RPD |
|---|---|---|---|
| `gemini-3.1-flash-lite` | 15 | 250,000 | 500 |
| `gemini-3.5-flash-lite` | 15 | 250,000 | 500 |
| `gemini-embedding-2` | 100 | 30,000 | 1,000 |

### What binds
- **RPD is the real constraint.** At 15 RPM a full day's quota takes about 34 minutes.
- **RPM:** one request every 4 s. The runner throttles itself to about 12 RPM (one request
  every 5 s) instead of relying on HTTP 429 retries. Concurrency above 1 does not help.
- **TPM** does not bind. Even a 2,000-token few-shot prompt × 15 RPM is 30K TPM.
- Forum reports describe 429 errors below the displayed limits, so retries with backoff
  (T10) are still needed.

### Embeddings (checked 2026-11, T10)
- **The embedding quota counts every text as one request**, even when many texts are sent
  in one batch call: 100 texts per minute and 1,000 per day. Batching saves round trips,
  not quota. `scripts/embed_train.py` paces by texts and by estimated tokens, stops at the
  daily quota (a 429 whose `quotaId` contains `PerDay`) and resumes from a checkpoint.
- On the free tier, embedding the 7,786 train reviews takes ~8 days of quota, and every
  dynamic few-shot review needs one more embedding (the query), so the API could serve at
  most ~1,000 dynamic analyses a day. On paid tier 1 the whole split takes ~3 minutes:
  `--rpm 2500 --tpm 800000 --daily-limit 10000`.
- **Incident (2026-12-05):** on the last free-tier day, saving the single-file checkpoint
  ran out of memory midway and overwrote it in place: 4,156 of 6,885 vectors were lost
  (2,729 were recovered from the truncated file and later matched the re-embedded ones bit
  for bit). Fixed: vectors are kept as float32 arrays, every batch is saved as its own part
  file, and every save writes a temporary file then swaps it in atomically. The split was
  then re-embedded on the paid tier in 197 s for ~$0.09.
- A list of plain strings sent to the SDK in one `Content` comes back as **one** vector:
  each text must be its own `Content` (LangChain's `embed_documents` already does this).
- `gemini-embedding-2` returns 3,072-dimension vectors that are already normalized, and
  currently ignores `task_type`. Both sides still send `SEMANTIC_SIMILARITY`.

### Timeouts
- google-genai sends the client timeout to the server as the `X-Server-Timeout` header. A
  call slower than `LLM_TIMEOUT_S` comes back as `504 DEADLINE_EXCEEDED`: our own deadline,
  not an outage. A `503` means the model is overloaded; at peak hours 3.1 returned it for
  whole runs, and rerunning off-peak worked.

## 4. Eval budget

Every (model, prompt version, review) is called **once**: responses are cached on disk, so
re-scoring, changing a metric or regenerating the report costs no quota. A schema-repair retry
is an extra request.

| Run | Requests per model | Days at 500 RPD |
|---|---|---|
| Checkpoint A: zero-shot on `dev_100` | 100 | 0.2 |
| One prompt iteration on `dev_100` | 100 | 0.2 (so at most ~4 iterations a day) |
| 3 configs (zero-shot, static, dynamic) on `test_500` | 1,500 | 3 |
| Urgency/routing set (150 reviews) × 3 configs | 450 | ~1 |
| CI smoke eval (`smoke_50`) | 50 per PR touching prompts | 0.1 |
| Train embeddings (once) | 7,786 embedding requests | ~8 (at 1,000 RPD) |
| Query embeddings for `dev_100` (shared by configs 5 and 6) | 100 embedding requests | 0.1 |

- The two models have separate quotas, so they run in parallel. The full comparison on
  `test_500` takes about **3 days** of quota, plus a margin for retries.
- The full test split (2,224 reviews) is run once, for the production config only: about
  **4.5 days** on one model. It is scheduled last.
- Local development and the deployed API **share the same quota**. Leave headroom on days
  when an eval run is planned.

### What T19 actually cost (paid tier 1, 2026-12-09 and 10)

| Run | Reviews | Time | Cost |
|---|---|---|---|
| 6 LLM configs on `test_500` | 6 × 500 | 10–18 min each, plus 2–6 min of Langfuse upload | $1.97 |
| 6 LLM configs on the gold set | 6 × 150 | under 2 min each | $0.55 |
| `fewshot_dynamic_35` on the full test split | 2,224 (500 from the cache) | ~1 h, resumed once after a network drop | ~$1.41 |
| **Total** | | | **~$3.93** (budget: $5) |

- Throttled at 1 s per model call (60 RPM) and 0.7 s per query embedding: far below the
  paid limits, so latency is measured without contention.
- Dynamic configs are slower to run (~18 min per 500) because each review waits for its
  query embedding first.
- Re-running the full test split replays everything from `evals/.cache/`: 0 API calls,
  2,224 cache hits, identical metrics, 45 s.
- Twice a DNS failure stopped a run (`getaddrinfo failed`). Cached responses survived both
  (entries are written atomically), and rerunning the same command resumed for free.

## 5. Data use on the free tier

On the free tier, Google may use prompts and responses to improve its products. That is
acceptable here: the inputs are reviews from a public research dataset. A deployment that
handles real customer reviews would need the paid tier.
