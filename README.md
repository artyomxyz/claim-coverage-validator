# Claim Coverage Validator

REST API service that ingests insurance policies and claim reports, extracts verbatim grounded policy citations (`quote`, `start`, `end`), and classifies coverage (`COVERED` | `NOT_COVERED` | `PARTIAL` | `UNCERTAIN`) with calibrated class probabilities via a dedicated Decision API.

**Demo video:** [Watch walkthrough (4m 24s)](https://drive.google.com/file/d/1uycbH6xhwisdymu_5uFuYq2087r2lPtZ/view)

## Requirements

- Python 3.11+ and [`uv`](https://docs.astral.sh/uv/)
- An OpenAI API key (`gpt-6-luna` for structured extraction + Decisions API), **or** local [`llama.app`](https://github.com/ggml-org/llama.cpp) (`LFM3-Omni-2B` + `Clef-Flash` via `/v1/systemone`)

## Setup & Run

```bash
# 1. Install dependencies
uv sync

# 2. Configure environment
# Option A: OpenAI
cp .env.openai.example .env
# Edit .env and set OPENAI_API_KEY

# Option B: Local llama.app (zero data leaves the machine)
cp .env.local.example .env.local

# 3. Start the API (Swagger UI at http://127.0.0.1:8000/docs)
make dev:openai     # uses .env
make dev:local      # uses .env.local
```

### Run Tests & Optional Demo UI

```bash
make test           # offline unit + REST API tests (no API key needed)
make demo           # optional Streamlit UI calling the running API
make ruff           # lint & format check
```

## API Endpoints

| Method & Path | Body | Response |
|---|---|---|
| `POST /policies` | `{"content": "<policy text>"}` | `201 {"policy_id": "<uuid>"}` |
| `POST /claims` | `{"content": "<claim text>"}` | `201 {"claim_id": "<uuid>"}` |
| `POST /validate` | `{"policy_id": "...", "claim_id": "..."}` | `200 ValidateCoverageOut` |

`ValidateCoverageOut` returns `decision`, `applicable_coverage`, `applicable_exclusions`, `deductible`, `evidence` (all verbatim `Citation(quote, start, end)`), `confidence`, `probabilities`, and `notes`.

## Approach

Validation runs as a **two-stage pipeline** rather than a single LLM call:

1. **Evidence extraction + span grounding** — An LLM extracts relevant coverage clauses, exclusions, deductible text, and supporting quotes as structured output. Every quote is then verified against the original policy text and converted to exact `(start, end)` character offsets (`Citation`); ungrounded quotes are dropped.
2. **Coverage classification via Decision API** — A decision model (`/v1/decisions` on OpenAI or `/v1/systemone` locally) receives the policy, claim, and verified citations and selects among `COVERED`, `NOT_COVERED`, `PARTIAL`, and `UNCERTAIN`, returning a calibrated confidence score and full class probability distribution.

### Why this split?

- **LLMs are poorly calibrated on verbalized confidence.** Asking a single LLM to output a `confidence` float tends to produce high scores (`0.85–0.99`) even on genuinely ambiguous cases. Delegating classification to a Decision API gives better-calibrated class probabilities across all four outcomes, making abstention thresholds actually useful.
- **No fabricated citations.** Treating quotes as grounded `(start, end)` spans guarantees every policy reference in the response exists verbatim in the stored policy. If no evidence can be verified, the validator zeroes confidence and escalates to `UNCERTAIN`.
- **Two distinct kinds of uncertainty.** `UNCERTAIN` is both a first-class choice (ambiguous policy wording or missing material facts) and a confidence-threshold gate (`< 0.75` on decisive outcomes) for model uncertainty.
- **Avoiding cascading bias.** Adjuster `notes` from Stage 1 are returned to the caller for review but intentionally excluded from Stage 2 input, preventing cautious extraction remarks from anchoring the classifier toward `UNCERTAIN`.
- **Provider-agnostic & local-ready.** Extraction and decision clients sit behind small protocols, allowing the same pipeline to run against OpenAI or fully on-device via `llama.app` when policy/claim data cannot leave the environment.

## Assumptions & Simplifications

- Policies and claims are plain text, self-contained (no external addenda/endorsements), and fit in a single model context window.
- Claim facts are treated as reported unless internally conflicting — there is no external verification of police reports, third-party insurers, or policy payment status.
- Policy-derived fields (`applicable_coverage`, `applicable_exclusions`, `deductible`) are returned as verbatim grounded `Citation` spans rather than parsed numeric payouts or waiver flags (policy-type agnostic and auditable).
- Abstention uses a single heuristic `0.75` confidence threshold rather than per-class thresholds calibrated on historical adjuster labels.
