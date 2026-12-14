# Talent Market Scout Agent

A LangGraph agent that turns a hiring request (role + location) into an evidence-backed talent market brief, output as JSON and Markdown from one validated Pydantic object.

**Core principle: the LLM interprets; Python counts and writes every number.** The LLM plans searches (tool calls), classifies relevance, extracts skills with verbatim spans, and picks which metrics matter. Python computes every metric and renders every sentence that contains a number. LLM text may contain no digits, number words or quantity words ("half", "most"...); it cites figures only as `{metric_id}` placeholders, which code replaces with text that always includes the subject (e.g. `SQL (25 of 100 analysed postings, 25%)`).

Implementation of `ARCHITECTURE_SPEC v2.1 (FINAL)`. Data source: Adzuna Jobs API (no scraping).

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev,ui,openai,google]"               # providers: anthropic (default), openai, google_genai
cp .env.example .env                                    # fill ADZUNA_APP_ID/KEY and the key(s) for your models
pytest                                                  # deterministic, no paid calls
```

Run:

```bash
python cli.py "Data Analyst, Bangalore" --out samples/clear          # no pause
python cli.py "Engineer, Texas" --out samples/ambiguous              # pauses and asks questions
python cli.py "Engineer, Texas" --answers '[["Civil", "Austin"]]'    # scripted answers, one list per pause
python cli.py "Data Analyst, Bangalore" --plan-approval              # human approval of the search plan
python cli.py "Data Analyst, Bangalore" --no-cache                   # bypass the 24 h Adzuna disk cache
streamlit run ui.py                                                   # minimal UI handling every pause
```

Each run writes `brief.json`, `brief.md`, `questions.json`, `evidence.json` (and `usage.json`) to the output directory, including runs that end without a brief (`InsufficientDataResult`).

### Samples (R10)

`samples/clear/` and `samples/ambiguous/` must be produced by **live** runs; this repo does not ship fabricated output. With credentials set:

```bash
python scripts/record_fixtures.py                                   # Day-1 live check of round-0 params
python cli.py "Data Analyst, Bangalore" --out samples/clear
python cli.py "Engineer, Texas" --out samples/ambiguous             # answer the questions when asked
```

---

## Graph

```
START -> intake --+-- clarify --------------> clarify ----------------> intake      (interrupt #1)
                  +-- confirm --------------> confirm_interpretation -> intake      (interrupt #1b)
                  +-- needs_input ----------> insufficient_data
                  +-- plan -----------------> plan_search
plan_search --+-- approve -> approve_plan (interrupt #2, SCOUT_PLAN_APPROVAL) -> execute_tools
              +-- execute -> execute_tools
execute_tools --+-- repair (max 1) -> plan_search
                +-- fatal ----------> insufficient_data
                +-- continue -------> dedupe_filter -> classify_relevance
classify_relevance --+-- broaden (max 2) -> broaden -> execute_tools
                     +-- analyse ---------> fan_out =Send=> analyse_batch xN
                     +-- empty -----------> insufficient_data
analyse_batch -> compute_metrics -> score_outlook -> write_brief -> validate_brief -> render -> END
insufficient_data -> render -> END
```

* **Checkpointer:** `MemorySaver` with an explicit msgpack allow-list of our Pydantic models (no "unregistered type" deserialization). Paused runs resume on the same `thread_id` with `Command(resume=...)`.
* **Tool calling (R5):** `search_jobs` is a LangChain `@tool(response_format="content_and_artifact")` bound with `bind_tools()`. The model chooses arguments; `execute_tools` validates them and **invokes the real tool**. Every tool call gets exactly one `ToolMessage` (invalid, duplicate, failed and successful calls alike). The artifact (postings) is read by the node and **not** stored in the message history.
* **Batched analysis (R7):** relevant postings are chunked into `EXTRACT_BATCH_SIZE` batches and dispatched with `Send`; `merge_by_id` merges results, so aggregates are identical across batch sizes (tested with 201 postings at batch sizes 20, 50 and 7).
* **Routers** are pure functions in `scout/graph.py`; nodes never route.

## Repository map

| Path | Purpose |
|---|---|
| `scout/config.py` | env vars and every configurable threshold (§3) |
| `scout/state.py` | `ScoutState` + reducers (`merge_by_id`, `append_list`, `add_messages`) |
| `scout/schemas.py` | all Pydantic models (§5) |
| `scout/llm.py` | model factory, retry + fallback, usage/cost records; the single LLM seam |
| `scout/jobs.py` | Adzuna client (retry/backoff/Retry-After, TTL disk cache) and `search_jobs` tool |
| `scout/normalize.py` | posting normalisation, fingerprint dedupe, location aliases, work-mode filter |
| `scout/skills.py` | canonical skills (C / C++ / C# / .NET distinct), span support check |
| `scout/metrics.py` | pure metric formulas (§8) and confidence (§10) |
| `scout/outlook.py` | outlook decision table O0-O8 (§9) |
| `scout/facts.py` | numeric sentence rendering, `describe_share`, grounding check |
| `scout/render.py` | JSON / Markdown / evidence / usage artifacts |
| `scout/nodes/*` | graph nodes; `scout/prompts/*` versioned prompts |
| `tests/` | 100 deterministic tests (fake LLM + mock HTTP transport through the real Adzuna client) |
| `evals/` | paid evals: intake routing, relevance precision / skill micro-F1, inference benchmark |

## State fields (R1)

| Field | Reducer | Meaning |
|---|---|---|
| `raw_request` | overwrite | the user's text, verbatim |
| `request` | overwrite | structured `HiringRequest` from intake |
| `intake_decision` | overwrite | `clear` / `clarify` / `confirm` / `needs_input` |
| `pending_questions` | overwrite | questions generated before the clarify interrupt |
| `confirm_prompt` | overwrite | neutral confirmation text (never suggests a discipline) |
| `qa_log` | append | every question and answer (`clarify`, `confirm`, `plan_edit`) |
| `clarification_count` | overwrite | clarify rounds completed |
| `assumptions` | append | defaults the agent applied |
| `defaults_applied` *(addition)* | overwrite | location widened after two unclear answers; drives the §10 downgrade |
| `stated_currency` *(addition)* | overwrite | currency the user stated explicitly; saved to the store at `render` |
| `messages` | add_messages | AIMessages with tool calls + ToolMessages only |
| `tool_repair_count` / `invalid_tool_calls` | overwrite | repair budget used / rejection reasons from the last `execute_tools` |
| `plan` / `plan_approved` | overwrite | `SearchPlan` built in code from tool-call args; approval flag |
| `round_index` | overwrite | 0 = initial search, 1-2 = broadening rounds |
| `query_history` | append | one `QueryRecord` per tool call (outcome, counts, cache, error) |
| `postings` / `relevance` / `excluded` / `extractions` | merge_by_id | normalised postings, verdicts, exclusion reasons, extractions keyed by ID |
| `fatal_error` | overwrite | e.g. credential failure |
| `failed_extraction_ids` | append | postings whose extraction failed (never treated as "skill absent") |
| `metrics` / `outlook` | overwrite | code-computed results |
| `brief_draft` *(addition)* | overwrite | LLM `BriefDraft` passed from `write_brief` to `validate_brief` |
| `result` | overwrite | `MarketBrief` or `InsufficientDataResult` |
| `usage` / `warnings` / `errors` | append | per-call usage records, warnings, errors |
| `status` | overwrite | `running` / `needs_input` / `ok` / `partial` / `insufficient_data` / `failed` |

## Implementation decisions and interpretations

Places where the spec left room, and what this code does:

1. **"Defaults applied" (§9, §10 downgrade)** means *fallback* defaults: the location widened after `MAX_CLARIFY_ROUNDS` unclear answers. Routine defaults (seniority `any`, work mode `any`, local currency) are recorded as assumptions but do not downgrade confidence; otherwise every brief would be downgraded.
2. **Structured output:** Anthropic models use `with_structured_output(method="json_schema")` (native structured outputs) because current Claude models reject forced `tool_choice`. Other providers use function calling. `temperature` is sent only if `LLM_TEMPERATURE` is set (current Claude models reject non-default sampling parameters).
3. **Default model:** `anthropic:claude-opus-5-5` (override with `LLM_MODEL`; optional `LLM_FALLBACK_MODEL`).
4. **`render` node** finalises status and saves a stated currency preference; files are written by `scout.render.write_artifacts` (CLI/UI) from the same result object.
5. **Broadening round 2** is also model-proposed (wider window, `keywords` allowed); if the model proposes nothing, code widens the primary title's window as a logged fallback.
6. **`demand.provider_matches`** uses Adzuna's `count` for the first successful round-0 title-only query. It is shown as context (Low confidence) and never multiplied or combined into a range.
7. **Skill metrics** are emitted for the top `MAX_SKILL_METRICS = 25` skills by count; every skill mention must have a span that appears verbatim in the ad and names the skill.
8. **Salary bounds** exist for `in`, `us`, `gb` (§3). Other countries get no implausibility filter and a warning.
9. **Location filter** matches the most specific component of the requested location ("Austin, Texas" -> Austin) against Adzuna `location.area` and `display_name`, alias-aware.
10. **Currency preference** is saved only when the user explicitly states a currency. If it differs from the postings' local currency, salaries are excluded (`currency_mismatch`); nothing is converted.
11. **Country/remote scope** searches send an empty `where`, which means the whole country (the country is part of the API path).

## Thresholds (hypotheses; check against live samples)

`EMPLOYERS_HIGH = 15`, `EMPLOYERS_LOW = 5`, `TOP_EMPLOYER_SHARE_MAX = 0.30`, `MIN_RELEVANCE_RATE = 0.5`, `CONF_HIGH/MEDIUM = 30/10`, `MIN_USABLE_SALARIES = 5`. Distinct employers are counted inside a fetch-capped sample (at most 5 pages x 50 per query), so the thresholds sit well below `TARGET_POSTINGS`.
*Live check (2026-12-14 samples, `claude-sonnet-5-5`):*

| Sample | Relevant / fetched | Distinct employers | Top-employer share | Round-0 relevance | Usable salaries | Outlook |
|---|---|---|---|---|---|---|
| Data Analyst, Bangalore | 77 / 350 | 60 | 3.9% | 60.0% | 8 | Hard to fill (O3) |
| Software Engineer, Austin | 105 / 315 | 56 | 13.3% (Amazon) | 88.2% | 59 | Hard to fill (O3) |

Both markets clear `EMPLOYERS_HIGH` by a wide margin and sit far below `TOP_EMPLOYER_SHARE_MAX`, so with two samples the employer thresholds do not yet discriminate between these markets; a thin-market sample is needed to test `EMPLOYERS_LOW`. Relevance passed `MIN_RELEVANCE_RATE` in both. Bangalore salary disclosure is low (8 usable), which correctly drops pay confidence to Low.

## Cost and inference benchmark

* **Cost per run** (from the samples' `usage.json`, `claude-sonnet-5-5` at $2 / $10 per MTok in/out):
  Data Analyst, Bangalore: 20 LLM calls, 95.7k / 31.1k tokens, **~$0.50**, 15 Adzuna calls (needed broadening rounds);
  Software Engineer, Austin: 14 LLM calls, 62.4k / 20.5k tokens, **~$0.33**, 8 Adzuna calls. Budget roughly $0.25-0.50 per run.
* **Benchmark: not run yet.** It needs hand-labelled postings (`export_for_labelling.py` then labels in `skills_gold.jsonl`); then run `python evals/benchmark_inference.py` (configs A 20/1, B 20/3, C 50/3; reject any config with lost IDs; choose the cheapest passing one). Defaults stay at batch 20 / concurrency 3 until measured.

## Evaluation

| Suite | Command | Paid |
|---|---|---|
| Unit + graph + failure tests (100) | `pytest` | no |
| Intake routing (5 clear / 5 ambiguous / 2 vague) | `python evals/evaluate_intake.py` | yes |
| Relevance precision, skill micro-F1 (20 labelled real postings) | `python evals/export_for_labelling.py`, label, then `python evals/evaluate_extraction.py` | yes |
| Inference benchmark | `python evals/benchmark_inference.py` | yes |

Results are written to `evals/results/evaluation_report.json`. The samples are small, so results are directional.

## Security

* No secrets in the repo; `.env` is git-ignored; the assessment PDF (`*.pdf`) is git-ignored.
* `scout/redact.py` strips `app_id` / `app_key` from logs; httpx request-URL logging is silenced; error messages are built without URLs. No credentialed URL or raw API response enters graph state or artifacts (raw responses live only in the local disk cache).
* Ad text is wrapped in `<ad id="...">` with an untrusted-data instruction and angle brackets escaped; outputs are schema-validated, skill spans are verified against the ad text, and LLM prose is digit/quantity-word checked. A test injects instructions into an ad and asserts they have no effect.

## Known limitations

1. Adzuna returns only excerpts, so skill shares are lower bounds.
2. Salary disclosure is low in some markets, so the band may be withheld; predicted pay is shown separately and never used for the band.
3. The outlook is a demand-side proxy; ads do not measure candidate supply. The thresholds are hypotheses.
4. Adzuna's match count is unverified and shown as context only; employer counts come from a fetch-capped sample, so the outlook thresholds are deliberately conservative.
5. Relevance, `role_specificity` and seniority signals are LLM judgements.
6. One data source; coverage varies by country and city.
7. `MemorySaver` / `InMemoryStore` are in-process; paused runs and preferences are lost on restart.
8. Evals are small and directional.

*Jobs data by Adzuna.*

## Deploy (Streamlit Community Cloud)

1. Push this repo to GitHub (`.env`, `.cache/`, `runs/` and PDFs are git-ignored).
2. At https://share.streamlit.io: **Create app** > pick the repo, branch `main`, main file `ui.py`;
   under **Advanced settings** choose Python 3.13 and paste the secrets from
   `.streamlit/secrets.toml.example` with real values.
3. `APP_PASSWORD` gates every run so visitors cannot spend your API credit; also consider
   making the app private (Settings > Sharing).

Secrets are exported to environment variables before `scout.config` loads (see `ui.py`), so no code
differs between local and cloud. Paused runs live in memory and are lost if the app restarts.
