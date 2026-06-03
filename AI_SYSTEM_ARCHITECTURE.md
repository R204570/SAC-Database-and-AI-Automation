# SAC AI System Architecture — How It Works

> This system turns a **plain-language service description** (entered on an intake form) into a **precise GST answer**: the correct 6-digit SAC code, its 4-digit heading, the single applicable rate clause, the CGST/SGST/IGST rates, the governing legal condition, and an honest list of any facts still missing to be certain.

It is a **hybrid engine**: a fast, deterministic retrieval-and-ranking core written in Python + scikit-learn over PostgreSQL, wrapped by an **LLM that makes the one genuinely hard legal decision** — choosing the right rate clause among lookalike candidates. The LLM never invents codes or rates; it only *selects* from rows the database returned, and the system gracefully degrades to a pure-deterministic answer if no LLM is reachable.

This document explains the architecture, the request flow, every component, and the design decisions behind them. The database it sits on is documented in `README_DATABASE_ARCHITECTURE.md`.

---

## 1. High-level architecture

```
            ┌────────────────────────────────────────────────────────────┐
            │                     Browser (intake form)                   │
            │            sac_intake_form.html  →  POST /api/search          │
            └───────────────────────────────┬──────────────────────────────┘
                                             │ JSON payload
                                             ▼
        ┌─────────────────────────────────────────────────────────────────┐
        │                      FastAPI app (app/main.py)                    │
        │   /  /result-example  /api/health  /api/search  /api/search/basic │
        └───────────────┬───────────────────────────────┬───────────────────┘
                        │                                 │
                        ▼                                 ▼
        ┌──────────────────────────────┐   ┌──────────────────────────────────┐
        │  LocalSacSearchEngine         │   │  OllamaSacAgent                    │
        │  (app/search_engine.py)       │   │  (app/ollama_agent.py)             │
        │  • TF-IDF service-code search │   │  • Picks the correct rate clause   │
        │  • rate fetch + rule ranking  │◄──┤    via LLM (Groq → Ollama)         │
        │  • discriminator evaluation   │   │  • LangGraph tool-calling loop     │
        │  • deterministic resolution   │   │  • Falls back to deterministic     │
        └───────────────┬───────────────┘   └──────────────────────────────────┘
                        │ SQL (psycopg2)
                        ▼
        ┌──────────────────────────────────────────────────────────────────┐
        │   PostgreSQL  (schema: sac)                                        │
        │   service_code_search_documents (matview) · resolved_rate_entries  │
        │   service_code_notes · rate_entries · rate_scopes · ...            │
        └──────────────────────────────────────────────────────────────────┘
```

**The division of labour is the key idea:**

| Decision | Who makes it | Why |
|---|---|---|
| *Which 6-digit service code?* | **Deterministic engine** (TF-IDF over notes) | Repeatable, fast, explainable |
| *Which rate clause under that heading?* | **LLM** (with deterministic fallback) | Requires reading nuanced legal carve-outs; the hard part |
| *Does a clause's condition hold?* | **Deterministic discriminator rules** | Must be exact and auditable |

---

## 2. Request flow, step by step

A `POST /api/search` with the form payload runs the following pipeline (`OllamaSacAgent.search`):

1. **Deterministic baseline** (`LocalSacSearchEngine.search`)
   - Build a single `query_text` from the form (service description + classification + discriminators + notes + notification serial).
   - **Find candidate service codes** — TF-IDF character n-gram similarity over the in-memory search index, boosted by section match and domain keyword rules. If the user gave a known 6-digit code, that's used directly.
   - **Resolve the heading** of the top candidate and **fetch its current rate rows** from `resolved_rate_entries` (heading-scoped + chapter-`99` fallbacks).
   - **Rank the rate rows** with a rules engine (text similarity + discriminator evaluation + clause-family logic).
   - Produce a provisional `recommended_result`, `possible_rate_outcomes`, and `missing_facts`.

2. **Provider health check** (`agent.healthcheck`)
   - Determine the available LLM provider order: **Groq first** (if `GROQ_API_KEY` set and SDK installed), then **Ollama** (if the local server is reachable and has a usable model).

3. **LLM rate-clause selection** (`_select_rate_entry`)
   - If a provider is available *and* there are candidates + rate rows, the LLM is shown: the resolved service code, the official notes, and the **competing rate rows** (descriptions, rates, conditions, discriminators).
   - It must return **strict JSON** naming one `rate_entry_id` from the supplied set, with `confidence`, a `reason`, `missing_facts`, and a single `follow_up_question`.

4. **Re-composition** (`apply_rate_choice`)
   - The chosen row is validated against the candidate set, promoted to the top, and the recommended result / outcomes / status are rebuilt **through the same deterministic helpers** — so the response stays internally consistent regardless of who chose the row.

5. **Graceful fallback** — at *any* failure (no provider, empty candidates, LLM error, invalid `rate_entry_id`), the system returns the **deterministic answer** with `engine_mode: "deterministic_fallback"` and a human-readable `reason`. The user always gets an answer.

The response is the deterministic result object **plus** an `agent` block describing what the LLM decided, its confidence, the provider/model used, and a full provider trace.

---

## 3. Component deep-dive

### 3.1 FastAPI service — `app/main.py`
The thin HTTP layer. On startup it constructs **one** `LocalSacSearchEngine` (which loads and vectorizes the whole search corpus into memory once) and wraps it in an `OllamaSacAgent`.

| Endpoint | Purpose |
|---|---|
| `GET /` | Serves the intake form (`sac_intake_form.html`) |
| `GET /result-example` | Serves a standalone example result page |
| `GET /api/health` | Indexed-document count, DB name, and full agent/provider health |
| `POST /api/search` | **Full hybrid** resolution (deterministic + LLM) |
| `POST /api/search/basic` | **Deterministic only** — no LLM, for debugging / speed |

DB connection is read from env vars (`SAC_DB_*` or `PG*`) with sensible localhost defaults. CORS is open (`*`) for local front-end use.

### 3.2 Deterministic engine — `app/search_engine.py`

This is the explainable core. Everything it does is reproducible and traceable.

**Loading & indexing.** On construction it reads every `node_level = 'service_code'` document from `service_code_search_documents` and fits a **TF-IDF vectorizer** (`analyzer="char_wb"`, 3–5 char n-grams) over their text. Character n-grams make matching **robust to typos, plurals, and wording differences** — "catering services" still matches "caterers".

**Candidate search (`search_candidates`).** Cosine similarity of the query vector against every document, then **rule-based boosts**:
- `+0.12` if the candidate's inferred section matches the form's section,
- keyword/lexical-overlap boosts (capped), plus
- a hand-tuned **food-service domain block** (`candidate_keyword_boost`) that rewards catering/restaurant/event/transport term co-occurrence and penalizes off-domain matches. (This is where real-world classification edge cases — outdoor catering vs. restaurant vs. rail catering — are nudged correctly.)

**Fact extraction (`extract_facts`).** Parses the query text into machine facts the rate rules can evaluate, e.g. `premises_category = specified_premises`, `service_type = outdoor_catering_with_venue_rental`, `transport_mode = rail`, `supplier_category = irctc`, `gta_opts_to_pay_gst`, `turnover_band`. Explicit form-provided facts always win.

**Rate ranking (`rank_rate_entries`).** For each rate row it computes a composite score from:
- TF-IDF (1–2 word) similarity between the query and the clause's legal `service_description`,
- **discriminator evaluation** (`evaluate_discriminator` → `match` / `needs_more_info` / `excluded`), heavily rewarding matched checks and penalizing failed ones,
- scope preference (`heading` rows favoured over chapter-wide `99` fallbacks),
- **clause-family logic** (`build_clause_family_info`) — the clever part: sibling sub-clauses of the same notification serial share a generic prefix and can't be told apart by text alone, so the engine compares each clause's **distinctive words** against the service. A specific carve-out only wins when its distinctive terms actually appear; otherwise the **residual "…other than (i)/(ia) above…" clause is the correct default**.

**Compliance summary (`build_compliance_summary`).** Derives ITC availability (`potentially_available` / `blocked` / `not_stated`) and exemption status (`nil_rated` / `taxable`) from the condition and remarks text.

**Discriminator engine (`evaluate_discriminator` / `compare_value`).** Evaluates `eq`, `not_eq`, `in`, `lte`, `gt` (supports `|`-delimited multi-key rules). A missing fact yields `needs_more_info` (and is surfaced to the user), a contradicted fact `excludes` the row. This is the auditable legal-rule layer — never delegated to the LLM.

### 3.3 LLM agent — `app/ollama_agent.py`

The agent's job is narrow and safe: **choose the single correct rate clause** and explain why.

**Multi-provider with automatic failover.**
- **Groq** (cloud, default model `llama-3.3-70b-versatile`) — used first when `GROQ_API_KEY` is configured. Streaming chat completions.
- **Ollama** (local, e.g. `qwen3.5:9b`, `llama3.1`) — used when the local server at `OLLAMA_HOST` is up and has a model. Supports native tool-calling.
- The `_chat` / `_llm_complete` paths try providers in order, record a `provider_trace`, and fall through on error.

**Two operating modes:**
1. **Clause-decider (primary, `_select_rate_entry`).** A single constrained completion: the model is given the resolved code, notes, and candidate rate rows and must return strict JSON selecting one `rate_entry_id`. The system prompt forbids inventing rates, enforces the residual-vs-carve-out rule, and requires the chosen id to exist in the candidate set. This is the path `search()` uses.
2. **LangGraph tool-calling loop (`_build_graph`, available when `langgraph` is installed).** A `prepare → assistant → tools → finalize` state graph that lets the model actively call database tools — `search_service_codes`, `get_service_code_context`, `get_heading_rate_options`, `find_applicable_rate_entries`, `evaluate_heading_rates`, and finally `submit_resolution`. Tool outputs are treated as authoritative; the deterministic baseline is only a hint. An inline-JSON fallback (`_parse_inline_tool_call`) lets models *without* native tool-calling participate by emitting `{"name":..., "parameters":...}`.

**Safety rails baked in:**
- The LLM can only pick from `rate_entry_id`s the database actually returned (validated before use).
- It cannot fabricate rates, codes, or rules — it selects and explains.
- Every LLM failure path returns the deterministic answer instead of an error.
- `missing_facts` + `follow_up_question` make the system **ask for the one missing fact** rather than guess silently.

---

## 4. The intake form & response contract

**Input** (`POST /api/search`) — a structured payload assembled by `sac_intake_form.html`:
```jsonc
{
  "service":        { "description": "standalone restaurant serving food" },
  "classification": { "section_code": "...", "section_name": "...",
                      "recipient_type": "...", "composite_nature": "..." },
  "professional":   { "known_service_code": "", "effective_date": "...",
                      "notification_serial": "...", "turnover_band": "..." },
  "discriminators": ["..."],
  "facts":          { "premises_category": "ordinary_premises" },
  "notes":          "free text"
}
```

**Output** — the deterministic result enriched with an `agent` block:
```jsonc
{
  "status": "resolved | needs_more_info | no_match",
  "query_text": "...",
  "facts": { "...": "..." },
  "candidates": [ { "node_code": "996331", "node_name": "...", "heading_code": "9963", "score": 0.83 } ],
  "rates": [ { "rate_entry_id": "...", "igst_rate": "5", "match_status": "match",
               "missing_facts": [], "compliance_summary": {...}, "score": 1.42 } ],
  "recommended_result": { "service_code": "996331", "heading_code": "9963",
                          "igst_rate": "5", "match_status": "match",
                          "condition_text": "...", "missing_facts": [] },
  "possible_rate_outcomes": [ ... ],
  "missing_facts": [ ... ],
  "engine_mode": "llm_rate_selection | deterministic_fallback",
  "agent": { "enabled": true, "provider": "groq", "model": "...",
             "confidence": "high", "reason": "...", "follow_up_question": "" }
}
```

`status` semantics: **`resolved`** = a confident clause with no missing facts; **`needs_more_info`** = best guess returned plus the facts/question needed to confirm; **`no_match`** = nothing to search on.

---

## 5. Why this design

- **Determinism where it must be auditable, LLM where judgement helps.** Tax answers must be defensible — codes and rule evaluation are reproducible; only the genuinely ambiguous clause choice uses a model, and even that is constrained to DB-provided options.
- **The database is authoritative.** The LLM reads and selects; it never authors rates. Every answer traces back to a `rate_entry_id`, its `condition_text`, and (via the schema) the source PDF page.
- **Always answers, never blocks.** Provider failover + deterministic fallback mean an outage downgrades quality, not availability.
- **Honest uncertainty.** `missing_facts` + a single `follow_up_question` turn "I'm not sure" into a productive next step instead of a wrong confident answer.
- **Cheap to scale reads.** The heavy joins are precomputed into a materialized view and the corpus is vectorized once in memory, so per-request work is small.

---

## 6. Running the AI system

### Dependencies (one command)
```
pip install psycopg2-binary httpx groq langgraph python-dotenv fastapi "uvicorn[standard]" scikit-learn
```
> `groq` and `langgraph` are optional — the system detects their absence and degrades gracefully (deterministic-only / no tool-calling).

### Configure (`app/.env`)
```
GROQ_API_KEY=your_key_here          # enables the cloud LLM (optional)
# GROQ_MODEL=llama-3.3-70b-versatile
# OLLAMA_HOST=http://127.0.0.1:11434  # enables the local LLM (optional)
# OLLAMA_MODEL=qwen3.5:9b
# SAC_DB_HOST / SAC_DB_PORT / SAC_DB_USER / SAC_DB_PASSWORD / SAC_DB_NAME
```

### Launch (after the database is built — see `README_DATABASE_ARCHITECTURE.md`)
```powershell
uvicorn app.main:app --reload --port 8000
```
Then open <http://localhost:8000/> for the intake form, or check <http://localhost:8000/api/health>.

---

## 7. Component / file map

| File | Responsibility |
|---|---|
| `app/main.py` | FastAPI endpoints; wires engine + agent; serves the form |
| `app/search_engine.py` | Deterministic search, ranking, fact extraction, discriminator evaluation |
| `app/ollama_agent.py` | LLM clause selection, multi-provider failover, LangGraph tool loop, fallback |
| `sac_intake_form.html` | Professional intake UI |
| `sac_result_restaurant_standalone.html` | Example rendered result |
| `app/.env` / `app/.env.example` | Provider keys + DB connection config |
