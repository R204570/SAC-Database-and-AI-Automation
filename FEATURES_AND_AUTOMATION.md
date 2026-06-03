# Features, Advantages & the Future AI-Automated GST-Notification Pipeline

> This document covers three things: (1) the **features** of the SAC database, (2) the **advantages** of the overall system, and (3) a concrete design for the **future AI-based automated pipeline** that monitors incoming GST notifications, proposes updates, routes them for human approval, and keeps the database current — and *why the existing schema makes this not just possible but straightforward.*

It builds on `README_DATABASE_ARCHITECTURE.md` (the schema) and `README_AI_SYSTEM_ARCHITECTURE.md` (the resolution engine).

---

## Part 1 — Features of the Database

### 1.1 Complete, faithful Chapter 99 model
- The **entire SAC hierarchy** (`chapter → section → heading → group → service_code`) as a self-referencing tree in `service_codes`.
- **~5,870 explanatory Includes/Excludes notes** (`service_code_notes`) — the legal language that actually distinguishes one service from another.
- **560 rate clauses** (`rate_entries`) with CGST / SGST-UTGST / IGST and their sub-clause structure.
- **76 normalized legal provisos** (`rate_condition_groups`) shared across rate rows.
- A **many-to-many rate↔heading bridge** (`rate_scopes`, 264 links) including chapter-wide fallbacks.

### 1.2 Machine-evaluable rate logic
Each rate row carries a **discriminator** (`key` / `operator` / `value`, operators `eq`/`not_eq`/`in`/`lte`/`gt`, `|`-combinable). The system can *compute* whether a clause applies to a given service instead of relying on prose interpretation — which is exactly what lets it disambiguate the many 5% / 12% / 18% lookalikes under one heading.

### 1.3 Built-in temporal versioning & audit trail
Every row carries `source_id`, `revision_id`, `valid_from`, `valid_to`, and `is_current`. Combined with the `revisions` and `source_documents` tables this gives:
- **point-in-time correctness** — you can answer "what was the rate on a given date,"
- a **non-destructive history** — superseded rows are closed, never deleted,
- **full provenance** — `source_pdf` + `source_page_no` trace each fact to a page of an official PDF.

### 1.4 Precomputed, multi-modal search
The `service_code_search_documents` **materialized view** rolls each code up with its heading and notes and pre-indexes it for **full-text** (`tsvector` + `unaccent`) *and* **fuzzy trigram** (`pg_trgm`) search — so lookups are typo-tolerant and fast.

### 1.5 Self-healing, idempotent ETL
The loader (`load_sac_to_postgres.py`) is **re-runnable**, repairs orphaned scope references automatically, and records every repair in a `load_warnings` audit table.

### 1.6 Portable & queryable
The data lives as plain CSVs (version-controllable, diff-able) and loads into PostgreSQL with one command — easy to move, review, and reproduce.

---

## Part 2 — Advantages of the System

| Advantage | What it means in practice |
|---|---|
| **Accuracy you can defend** | Every answer resolves to a real `rate_entry_id`, its `condition_text`, and a source PDF page. Nothing is hand-waved. |
| **Hybrid: deterministic + AI** | Reproducible rules do the auditable work (code lookup, condition evaluation); the LLM only makes the genuinely ambiguous clause call — and only from DB-supplied options. |
| **Always available** | Provider failover (Groq → Ollama) plus deterministic fallback means an LLM outage downgrades *quality*, never *availability*. |
| **Honest about uncertainty** | When a deciding fact is missing, the system says so (`missing_facts`) and asks **one** targeted `follow_up_question` instead of guessing. |
| **Explainable** | Scores, matched/missing discriminator checks, clause-family reasoning, and an LLM `reason` are all returned — a tax professional can see *why*. |
| **Fast & scalable reads** | Heavy joins are precomputed in a matview; the search corpus is vectorized once in memory. |
| **Private / local option** | Can run entirely offline with Ollama + local PostgreSQL — no data leaves the machine. |
| **Cheap to extend** | New service domains or rate rules are just new CSV rows + a reload; no schema surgery. |
| **Separation of concerns** | DB, deterministic engine, and LLM agent are independently testable and replaceable. |

---

## Part 3 — The Future AI-Automated GST-Notification Pipeline

### 3.1 The problem it solves
GST rates and SAC notes change continually — CBIC issues rate notifications, corrigenda, and circulars. Today, keeping a SAC database current is **manual, slow, and error-prone**. The goal of this pipeline is to **monitor incoming GST notifications, understand what changed, draft the exact database update, and route it to a human for approval** — turning weeks of manual reconciliation into a same-day review queue, *without ever auto-applying a tax change unreviewed.*

### 3.2 Why the existing schema makes this straightforward
This is the payoff of the design choices in Part 1. The database was built **change-ready**:

- **Versioning is native.** Applying a change = closing the old row (`valid_to`, `is_current = FALSE`) and inserting a new revision row. No destructive edits, no migrations — the pipeline writes the *same shape of data the loader already writes.*
- **`revisions` + `source_documents` already model "a notification."** A new notification is just a new `source_documents` row + a `revisions` row; every changed fact links back to it for free.
- **Provenance is built in.** The pipeline can record exactly which notification page each proposed change came from (`source_pdf`, `source_page_no`).
- **Discriminators are structured.** Because rate logic is already `key/operator/value`, an LLM can emit a *proposed* discriminator change as structured JSON the system can validate — not freeform prose.
- **The CSV staging layer is a natural "proposed change" format.** A proposed update is just candidate rows in the same seven-table shape, so it can be diffed, reviewed, and loaded with the existing, tested ETL.
- **`load_warnings` shows the pattern for a review queue.** The system already captures "things a human should look at"; the approval queue is the same idea, promoted to a first-class workflow.

In short: **the future pipeline doesn't require re-architecting anything — it reuses the versioning, provenance, ETL, and AI extraction layers that already exist.**

### 3.3 Proposed pipeline architecture

```
 (1) WATCH            (2) INGEST           (3) UNDERSTAND        (4) DIFF
 CBIC notifications → fetch PDF/HTML  →  LLM extraction +    →  compare proposed
 RSS / portal /         + OCR/parse       structuring into      rows vs. current
 email scrape                             candidate rows        is_current rows
      │                                         │                    │
      ▼                                         ▼                    ▼
 ┌──────────────────────────────────────────────────────────────────────────┐
 │ (5) PROPOSAL QUEUE  —  pending_changes (new table, mirrors the 7-table     │
 │     shape) + a human-readable diff + provenance + AI confidence + rationale│
 └───────────────────────────────┬────────────────────────────────────────────┘
                                  ▼
 ┌──────────────────────────────────────────────────────────────────────────┐
 │ (6) HUMAN APPROVAL  —  reviewer UI: approve / edit / reject each proposed   │
 │     row.  NOTHING is applied to live data without explicit approval.        │
 └───────────────────────────────┬────────────────────────────────────────────┘
                                  ▼
 ┌──────────────────────────────────────────────────────────────────────────┐
 │ (7) APPLY  —  on approval: insert new source_documents + revisions, close   │
 │     superseded rows (valid_to / is_current=FALSE), insert new rows,         │
 │     REFRESH MATERIALIZED VIEW.  Fully audited, reversible.                  │
 └──────────────────────────────────────────────────────────────────────────┘
                                  ▼
              (8) NOTIFY  —  changelog + alerts to subscribers
```

### 3.4 Stage-by-stage

1. **Watch.** A scheduled job polls CBIC sources (notification RSS, the GST portal, or a monitored inbox) for new/amended notifications and circulars. New documents are queued; already-seen ones are skipped (dedupe by document number + hash).

2. **Ingest.** Download the PDF/HTML, run text + table extraction (and OCR for scanned pages), and capture page numbers for provenance.

3. **Understand (AI extraction).** An LLM, given the same domain context the resolution engine uses, extracts the **structured changes**: which heading/serial/clause is affected, the new CGST/SGST/IGST, the condition text, and any discriminator. Output is **strict JSON in the seven-table shape** — the format the loader already understands.

4. **Diff.** Compare each proposed row against the current `is_current` rows (matched by `business_key` / heading + serial + clause). Classify every change as **new / amended / superseded / withdrawn**, and flag low-confidence or ambiguous extractions for closer human attention.

5. **Proposal queue.** Persist proposals to a `pending_changes` staging area (same column shapes as the live tables) alongside: a human-readable before/after diff, the source notification + page, the AI's **confidence and rationale**, and any validation warnings. This is the safe holding area — analogous to today's `load_warnings`, promoted to a workflow.

6. **Human approval (the gate).** A reviewer dashboard lets a tax professional **approve, edit, or reject** each proposed row individually. **No tax-affecting change is ever auto-applied.** The reviewer sees the AI's reasoning and the original notification side-by-side. Edits are captured so the model can be improved over time.

7. **Apply (transactional, audited, reversible).** On approval the system, in one transaction:
   - inserts a `source_documents` row for the notification and a `revisions` row,
   - **closes superseded rows** (`valid_to = effective_date - 1`, `is_current = FALSE`) — never deletes,
   - inserts the new `rate_entries` / `rate_scopes` / `service_code_notes` rows with `is_current = TRUE` and correct validity windows,
   - `REFRESH MATERIALIZED VIEW sac.service_code_search_documents`.
   Because history is preserved, any apply can be rolled back by reopening the superseded revision.

8. **Notify.** Emit a changelog entry and alert subscribers (the resolution API automatically serves the new rates on its next query — no redeploy needed, since it reads `is_current` rows live).

### 3.5 Approval & control model

- **Human-in-the-loop is mandatory** for anything that changes a rate, condition, or code. The AI *proposes*; a person *decides*.
- **Confidence-tiered routing (optional):** trivial, high-confidence, non-rate changes (e.g. a typo fix in a note) could be fast-tracked, while any rate change always requires sign-off. The tier policy is configurable.
- **Every action is attributable:** who approved, when, from which notification, with what AI rationale — all stored against the `revisions` row.

### 3.6 How flexible it is

The pipeline is deliberately **modular and swappable**, so it bends to future needs without redesign:

- **Source-agnostic watcher.** Add a new notification source (a new RSS feed, a state portal, an email rule) by adding a connector — the rest of the pipeline is unchanged.
- **Model-agnostic extraction.** It reuses the resolution engine's **Groq → Ollama failover**; swap or upgrade models (cloud or fully local/offline) without touching the schema.
- **Format-stable interface.** Because proposals use the **same seven-table CSV shape** as the existing loader, the extraction model, the diff engine, and the apply step all speak one contract. Improving one stage doesn't break the others.
- **Schema already absorbs change.** New rate structures, new discriminator keys, new note types, or even new service domains are **additional rows**, not migrations.
- **Configurable governance.** Approval thresholds, auto-apply tiers, reviewer roles, and notification rules are policy, not code — tunable as the organization's risk appetite changes.
- **Backwards-compatible queries.** Because everything is versioned, adding the pipeline never breaks existing point-in-time queries; the resolution API keeps working throughout.
- **Reversible by construction.** Non-destructive versioning means even an approved-but-wrong change can be unwound cleanly.

### 3.7 What it delivers

- **Currency:** the database tracks GST law within a review cycle instead of lagging by weeks.
- **Safety:** no unreviewed tax change ever reaches production.
- **Auditability:** every change is sourced, reasoned, approved, dated, and reversible.
- **Effort reduction:** humans review a focused diff instead of reading and transcribing entire notifications.
- **Continuity:** the live resolution API consumes the new rates automatically, with zero downtime.

---

## Summary

The database is a **complete, versioned, provenance-rich, machine-evaluable** model of GST Chapter 99. The system pairs **reproducible deterministic logic** with an **LLM that only makes the hard, constrained decisions**, and is honest about uncertainty. Crucially, the same properties that make the database trustworthy today — native versioning, structured discriminators, built-in provenance, idempotent ETL, and a stable CSV contract — are exactly what make the **future AI-automated notification pipeline** a natural extension rather than a rebuild: it watches, understands, diffs, and proposes — and a human always approves before the law-of-record changes.
