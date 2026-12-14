# Talent Market Scout: one-page write-up

**Problem.** A recruiter types "Data Analyst, Bangalore" and needs a defensible view of the market: demand, who is hiring, disclosed pay, which skills to lead with, and how hard the role will be to fill. Such a brief is only useful if every number can be traced back to real postings.

## Architecture

A LangGraph `StateGraph` with typed state, reducers and pure routers:

`intake -> (clarify | confirm)* -> plan_search -> [approve_plan] -> execute_tools -> dedupe_filter -> classify_relevance -> (broaden -> execute_tools)* -> fan_out -> analyse_batch xN (Send) -> compute_metrics -> score_outlook -> write_brief -> validate_brief -> render`

The core rule: **the LLM interprets; Python counts and writes every number.**
* **LLM (Claude via LangChain):** resolves the request into a `HiringRequest`, plans `search_jobs` calls with `bind_tools()`, screens relevance, extracts skills with verbatim spans, and writes short implications.
* **Code:** validates every tool call, calls the Adzuna API (retries, TTL cache), deduplicates by content fingerprint, filters by location and work mode, computes every metric and confidence tag, applies a rule table (O0-O8) for the hiring outlook, and renders every numeric sentence.
* **Grounding:** LLM prose may not contain digits, number words or quantity words. Figures are cited as `{metric_id}` placeholders that code resolves into subject-bearing text, so a number cannot land on the wrong skill. A violation gets one repair call, then a code template.
* **Evidence:** `evidence.json` stores each metric's method, numerator and denominator, and the per-posting values used (salary bounds, skill span, employer, source URL, retrieval time), so pay medians and skill shares can be recomputed from that file alone.

## Human-in-the-loop

* **Clarification before any API spend.** If the role discipline or location is ambiguous, `interrupt()` pauses with at most two questions. For "Engineer, Texas" the agent asked which discipline and which city; the answers ("Software", "Austin") are stored in `questions.json`.
* **No silent guessing.** After two unclear rounds, location widens to the stated region (recorded as an assumption), and the role goes to a neutral confirmation: name a discipline or reply "all". The agent never picks a discipline itself.
* **Optional plan approval** (`--plan-approval`): the user can edit search title variants; edits are re-validated against the request's geography.
* State is checkpointed per thread (`MemorySaver`), so pauses resume exactly where they stopped in both the CLI and the Streamlit UI.

## Failure modes and how they are handled

| Failure | Handling |
|---|---|
| Adzuna 429/5xx, timeouts | Backoff retries honouring `Retry-After`; a failed request is never treated as "zero jobs" |
| Bad credentials (401/403) | Fatal: the run stops with a clear message instead of an empty brief |
| Invalid LLM tool arguments | Validated in code; one repair pass, then the valid calls run |
| Too few relevant postings | Up to two broadening rounds (wider window, related titles); zero relevant postings produce an `InsufficientDataResult`, never an invented brief |
| LLM skips posting IDs or invents skills | Missing IDs retried once, then excluded with a reason; skill mentions without a verbatim span in the ad are dropped |
| Prompt injection in job ads | Ad text is wrapped and marked untrusted; it cannot change the plan or the numbers |
| Low salary disclosure, excerpt-only text | Confidence drops to Low; skill shares are labelled lower bounds; Adzuna-predicted salaries never enter the band |
| Credential leakage | Logs and all output files are redacted; Adzuna tracking params (which carry the app ID) are stripped from links |
| LLM provider outage | Optional fallback model via `LLM_FALLBACK_MODEL` |

**Live results** (`claude-sonnet-5-5`): Data Analyst, Bangalore had 77 relevant of 350 fetched postings, 60 employers, ~$0.50; Software Engineer, Austin had 105 relevant of 315 fetched, 56 employers, median disclosed pay USD 169k from 59 salaries, ~$0.33. 108 offline tests cover the full graph with a fake LLM and a mocked Adzuna server.

## What's next

1. **Run the evals on labelled data:** hand-label ~100 postings to measure skill-extraction F1 and relevance precision, and run the batch-size benchmark (batch 20 vs 50, concurrency 1 vs 3).
2. **Calibrate thresholds** with thin-market samples. Both live samples cleared the employer thresholds easily, so they don't yet discriminate.
3. **More data sources** (a second job board, government wage data) to fix low salary disclosure and the single-source bias.
4. **Durable state:** a Postgres checkpointer and store, so paused runs and preferences survive restarts and scale past one process.
5. **Lower cost and latency:** prompt caching for the repeated system prompts, and a smaller model for relevance screening.
6. **Trend view:** repeat runs over time to show demand and pay movement rather than a single snapshot.
