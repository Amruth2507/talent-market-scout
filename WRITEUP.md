# Talent Market Scout: write-up

**Problem.** A recruiter types "Data Analyst, Bangalore" and needs a defensible view of the market: how much demand there is, who is hiring, what pay employers actually disclose, which skills to lead with, and how hard the role will be to fill. A brief like this is only useful if every number in it can be traced back to postings.

**Approach.** A LangGraph `StateGraph` with typed state and pure routers. The design rule is **the LLM interprets; Python counts and writes every number**:

* The LLM resolves the request (`IntakeResult`), chooses `search_jobs` arguments through `bind_tools()`, screens relevance, extracts skills with verbatim spans, and writes short implications.
* Code validates every tool call, runs the real Adzuna tool, deduplicates by content fingerprint, computes every metric, assigns every confidence tag, applies the outlook decision table, and renders every numeric sentence.
* LLM prose may not contain digits, number words or quantity words. It cites figures as `{metric_id}` placeholders, which code resolves to text that includes the subject, so a number cannot drift onto the wrong skill. A violation triggers one repair call, then a code template.

**Human in the loop.** Ambiguity is limited to the two essentials (role discipline, location) and resolved with `interrupt()` before any API call. After two unclear answers, the location widens to the stated region (recorded as an assumption), and the role goes to a neutral confirmation: name a discipline or reply "all". The agent never picks a discipline itself. An optional plan-approval pause lets the user edit title variants; edits are re-validated against the request's geography.

**Evidence.** `evidence.json` holds, for every metric, its method, numerator/denominator and the per-posting values used (salary bounds, midpoint, predicted flag, skill span, employer, source URL, retrieval time), so median pay, employer rankings and skill shares can be recomputed from that file alone. Demand is shown as separate labelled numbers (Adzuna's unverified count, postings screened, postings verified relevant) and never multiplied together, because the screened sample is not random.

**Robustness.** Retries with backoff that honour `Retry-After`; credential errors are fatal and stop the run; failed requests are never treated as empty results. Missing IDs in LLM output are retried once and then excluded with a reason. Failed extractions never count as "skill absent". Tool-call repair is limited to one pass. Zero relevant postings produce an `InsufficientDataResult`, not an invented brief.

**Trade-offs.**
* *Native structured outputs vs function calling.* Current Claude models reject forced tool choice, so Anthropic runs use JSON-schema structured outputs; other providers keep function calling.
* *Batch size vs reliability.* Extraction starts at 20 postings per batch with three in parallel. Larger batches cut per-call overhead but raise the risk of skipped IDs. The §16 benchmark decides this on real data. *(TODO: insert the measured result.)*
* *Conservative outlook.* Employer counts come from a fetch-capped sample, so thresholds are deliberately low and weak coverage or relevance falls back to a neutral "Competitive" with Low confidence.

**Verification.** 100 deterministic tests run the full graph offline. A rule-based fake LLM stands in for the model, and an HTTP mock is served through the real Adzuna client, so retries, paging and caching run as in production. The tests cover the spec's worked salary example, every required outlook case, the grounding check, pause/resume, thread isolation, invalid tool arguments, injected ad instructions and 201-posting batching at three batch sizes. Paid evals (intake routing, relevance precision, skill micro-F1, inference benchmark) are scripted but need credentials and hand-labelled data.

**Limitations.** Excerpt-only text (skill shares are lower bounds), low salary disclosure in some markets, a single data source, in-process memory, and small directional evals.
