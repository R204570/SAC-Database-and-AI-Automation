# SAC Chapter 99 — Database Architecture

> A normalized, fully-audited PostgreSQL database that holds the entire **GST Services Accounting Code (SAC) Chapter 99** classification tree together with every **CGST / SGST-UTGST / IGST** rate clause, its legal conditions, and the discriminators needed to pick the correct rate for a real-world service.

This document describes **what the database is, how it is structured, why it is structured that way, and how to build and query it.** It is the source of truth for the schema; the AI layer is documented separately in `README_AI_SYSTEM_ARCHITECTURE.md`.

---

## 1. Where the data comes from

The database is extracted from the official **CBIC** source PDFs (kept in `Raw Data/`) and staged as seven CSV files in `CSV DATABASE/`:

| Source PDF | Used for |
|---|---|
| `Scheme of Classification of Services.pdf` | The full Chapter 99 hierarchy (sections → headings → groups → service codes) |
| `SAC Code Plus Product Description.pdf` | Explanatory **Includes / Excludes** notes per code |
| `SAC Rate Booklet.pdf` | The GST rate entries, serials, clauses, and conditions |
| `SAC.pdf` | Supplementary reference |

Everything that the application consumes is **derived from the CSVs at load time** — the CSVs are the portable, version-controllable representation of the dataset, and PostgreSQL is the queryable runtime.

### CSV staging files (`CSV DATABASE/`)

| File | Rows* | Loads into table |
|---|---|---|
| `sac_source_documents.csv` | 5 | `source_documents` |
| `sac_revisions.csv` | 5 | `revisions` |
| `sac_service_codes.csv` | 940 | `service_codes` |
| `sac_service_code_notes.csv` | 5,870 | `service_code_notes` |
| `sac_rate_condition_groups.csv` | 76 | `rate_condition_groups` |
| `sac_rate_entries.csv` | 560 | `rate_entries` |
| `sac_rate_scopes.csv` | 264 | `rate_scopes` |

\* Approximate row counts at time of writing.

---

## 2. Design principles

1. **Normalized, not flat.** Rates, conditions, scopes, notes, and the code hierarchy each live in their own table. This eliminates duplication (one legal proviso shared by 30 rate rows is stored once in `rate_condition_groups`) and lets each concept evolve independently.
2. **Rates attach to 4-digit headings, not 6-digit codes.** A GST notification sets a rate for a *heading* (e.g. `9963`), and many 6-digit service codes inherit it. The `rate_scopes` table is the many-to-many bridge that records this, including chapter-wide (`99`) fallbacks.
3. **Everything is temporally versioned and auditable.** Every row carries `source_id`, `revision_id`, `valid_from`, `valid_to`, and `is_current`. Nothing is ever destructively edited — a superseded rate is closed out (`is_current = FALSE`) and a new revision row is added. This is what makes the **automated GST-notification pipeline** (see `README_FEATURES_AND_AUTOMATION.md`) possible.
4. **Provenance on every fact.** `source_pdf` + `source_page_no` (or page ranges) point back to the exact page of the official PDF a row was extracted from, so any answer can be traced to law.
5. **Search is precomputed.** A materialized view rolls each service code up with its parent heading and all of its notes into one searchable document, indexed for both full-text and fuzzy (trigram) search.

---

## 3. The seven core tables

```
source_documents ──< revisions
        │                 │
        ▼                 ▼
   (referenced by every table below via source_id / revision_id)

service_codes ──< service_code_notes
   │  (self-referencing hierarchy: chapter→section→heading→group→service_code)
   │
rate_condition_groups ──< rate_entries >── rate_scopes
                                  │              │
                          (heading/chapter scope_code links rates to headings)
```

### 3.1 `source_documents`
Master list of the official PDFs / notifications the data came from.

| Column | Type | Notes |
|---|---|---|
| `source_id` (PK) | TEXT | Stable identifier |
| `source_name` | TEXT | Human name |
| `source_type` | TEXT | e.g. classification scheme, rate notification |
| `source_file` | TEXT | Original file name |
| `remarks` | TEXT | |

### 3.2 `revisions`
The audit trail. Each revision ties a batch of data to a source and an effective date window.

| Column | Type | Notes |
|---|---|---|
| `revision_id` (PK) | TEXT | |
| `source_id` (FK→source_documents) | TEXT | |
| `revision_type` / `revision_label` | TEXT | What changed |
| `effective_from` / `effective_to` | DATE | Legal validity window |
| `is_current` | BOOLEAN | |

### 3.3 `service_codes` — the classification hierarchy
A **self-referencing tree** covering the full Chapter 99 structure: `chapter → section → heading → group → service_code`.

| Column | Type | Notes |
|---|---|---|
| `node_id` (PK) | TEXT | |
| `node_code` (UNIQUE) | TEXT | The SAC code itself (e.g. `9963`, `996331`) |
| `node_level` | TEXT | `chapter` / `section` / `heading` / `group` / `service_code` |
| `parent_node_id` / `parent_node_code` | TEXT (self-FK) | Links a node to its parent |
| `node_name` | TEXT | Official description |
| `source_pdf` / `source_page_no` | | Provenance |
| `valid_from` / `valid_to` / `is_current` | | Versioning |

Indexes: `node_level`, `parent_node_code`, `is_current`, plus a **GIN trigram index** on `lower(node_name)` for fuzzy name search.

### 3.4 `service_code_notes` — the semantic gold
The **Includes / Excludes** explanatory notes for each code. This is the largest table (~5,870 rows) and the **primary text the AI layer searches against** — the legal "this code covers X but not Y" language is what disambiguates one service from another.

| Column | Type | Notes |
|---|---|---|
| `note_id` (PK) | TEXT | |
| `node_code` (FK→service_codes.node_code) | TEXT | |
| `note_type` | TEXT | e.g. `includes` / `excludes` |
| `note_text` | TEXT | Free text — indexed with GIN trigram |

### 3.5 `rate_condition_groups` — normalized legal provisos
Reusable condition text (e.g. *"provided that credit of input tax has not been taken…"*). Stored once, referenced by many rate entries.

| Column | Type |
|---|---|
| `condition_group_id` (PK) | TEXT |
| `condition_text` | TEXT |
| `start_page_no` / `end_page_no` | INTEGER |

### 3.6 `rate_entries` — the GST rates
The core rate table. One row = one rate clause from a notification, including the **discriminator** that decides *when* this clause applies.

| Column | Type | Notes |
|---|---|---|
| `rate_entry_id` (PK) | TEXT | |
| `business_key` | TEXT | Stable cross-revision key |
| `serial_no` / `clause_code` | TEXT | Notification serial + sub-clause (e.g. `7`, `(ii)`) |
| `service_description` | TEXT | The legal wording of the clause (GIN trigram indexed) |
| `cgst_rate` / `sgst_utgst_rate` / `igst_rate` | TEXT | Rates (kept as TEXT to preserve `Nil`, `2.5`, etc.) |
| `condition_group_id` (FK) | TEXT | Links to the proviso |
| `discriminator_type` / `discriminator_key` / `discriminator_operator` / `discriminator_value` | TEXT | The decision logic — see below |
| `row_type` | TEXT | `rate_entry` vs. structural/header rows |

**Discriminators** are the heart of rate selection. They encode a machine-evaluable rule such as *"applies when `premises_category = specified_premises`"*. The operator vocabulary is `eq`, `not_eq`, `in`, `lte`, `gt`. Multiple keys can be combined with a `|` delimiter (key/op/value are split in parallel). This is what lets the engine answer "which of these five 18%/5%/12% clauses is the right one for *this* service?"

### 3.7 `rate_scopes` — the rate ↔ heading bridge
The many-to-many link recording **which headings (or the whole chapter) a rate entry applies to**.

| Column | Type | Notes |
|---|---|---|
| `rate_scope_id` (PK) | TEXT | |
| `rate_entry_id` (FK→rate_entries) | TEXT | |
| `scope_level` | TEXT | `heading` or `chapter` |
| `scope_code` | TEXT | e.g. `9963`, or `99` for chapter-wide |

### 3.8 `load_warnings` — load-time data quality log
A `BIGSERIAL` table populated by the loader whenever it has to repair data (e.g. an orphan `rate_scope` that had to be expanded across sub-clauses). Lets you audit exactly what the ETL changed.

---

## 4. Views & search layer

| Object | Purpose |
|---|---|
| `active_service_codes` (view) | `service_codes WHERE is_current` |
| `active_rate_entries` (view) | Current rows where `row_type = 'rate_entry'` |
| `resolved_rate_entries` (view) | Joins `rate_entries` + `rate_condition_groups` + `rate_scopes` into one denormalized row — **the single object the application reads rates from** |
| `service_code_search_documents` (**materialized view**) | The search index |

### The search materialized view
This is the most important derived object. A **recursive CTE** walks every current service code up to its 4-digit heading, then rolls up:

- the code, its name, and level,
- its parent heading code + name,
- the **concatenated text of all its current notes**,

into a single `search_text` string, and precomputes two search representations:

- `search_vector` — a PostgreSQL `tsvector` (with `unaccent`) for **full-text search**,
- a **GIN trigram index** on `lower(search_text)` for **fuzzy / typo-tolerant search**.

This is what makes the AI layer's lookup fast: instead of joining four tables per query, it reads one pre-built, fully-indexed document per service code.

### Required extensions
The loader enables these automatically:
- `pg_trgm` — trigram fuzzy matching
- `unaccent` — accent-insensitive full-text search

---

## 5. Building the database

### Prerequisites
- PostgreSQL running (the loader defaults to **host `localhost`, port `5433`**, user `postgres`, database `postgresql`, schema `sac`).
- Python dependencies:

```
pip install psycopg2-binary
```

### Run the loader

```powershell
python postgresql\load_sac_to_postgres.py
```

Optional overrides (all have defaults):

```powershell
python postgresql\load_sac_to_postgres.py `
  --host localhost --port 5433 --user postgres --password "Admin@123" `
  --database postgresql --schema sac
```

### What the loader does (`postgresql/load_sac_to_postgres.py`)
1. Creates the target database if it does not exist.
2. Enables `pg_trgm` and `unaccent`.
3. **Drops and recreates** the `sac` schema from `postgresql/schema.sql` (idempotent — safe to re-run).
4. Loads all seven CSVs in dependency order, parsing dates (`%d-%m-%Y`), booleans, and ints, and normalizing blanks to `NULL`.
5. Repairs orphan `rate_scopes` (expanding a scope that points at a now-split rate entry across its sub-clauses) and logs each repair to `load_warnings`.
6. `REFRESH MATERIALIZED VIEW sac.service_code_search_documents`.
7. Prints a per-table row count summary.

> **Note on CSV location:** the loader resolves CSV paths relative to the project root. Keep the seven `sac_*.csv` files reachable from the path the loader expects (the staging copies live in `CSV DATABASE/`).

---

## 6. Example queries

**Find a heading's current rate options (what the app actually queries):**
```sql
SELECT rate_entry_id, serial_no, clause_code, service_description,
       cgst_rate, sgst_utgst_rate, igst_rate, condition_text,
       discriminator_key, discriminator_operator, discriminator_value
FROM sac.resolved_rate_entries
WHERE is_current = TRUE
  AND ( (scope_level = 'heading' AND scope_code = '9963')
     OR (scope_level = 'chapter' AND scope_code = '99') )
ORDER BY rate_entry_id;
```

**Fuzzy-search a service description against the precomputed index:**
```sql
SELECT node_code, node_name, heading_code, heading_name
FROM sac.service_code_search_documents
WHERE lower(search_text) % lower('standalone restaurant food')   -- trigram similarity
ORDER BY similarity(lower(search_text), lower('standalone restaurant food')) DESC
LIMIT 5;
```

**Walk a code to its heading and read its notes:**
```sql
SELECT note_type, note_text
FROM sac.service_code_notes
WHERE node_code = '996331' AND is_current = TRUE
ORDER BY note_id;
```

---

## 7. Entity-relationship summary

```
source_documents (1) ───< (N) revisions
       │                        │
       └────────────┬───────────┘   every table carries source_id + revision_id
                    │
   ┌────────────────┼─────────────────────────────────────────┐
   ▼                ▼                                           ▼
service_codes   service_code_notes                    rate_condition_groups
   │ ▲ (self FK on parent_node_code)                           │
   │ └── note.node_code ──┘                                    ▼
   │                                            rate_entries (condition_group_id FK)
   │                                                  │
   └─ (walked to 4-digit heading) ── scope_code ──< rate_scopes (rate_entry_id FK)
```

The join path the application follows:

> **note_text (search)** → `node_code` → walk up to 4-digit **heading** → `rate_scopes.scope_code` → `rate_entries` → **CGST / SGST / IGST + conditions**, then evaluate **discriminators** to pick the one correct clause.

---

## 8. File map

| Path | Role |
|---|---|
| `postgresql/schema.sql` | Full DDL: tables, indexes, views, materialized view |
| `postgresql/load_sac_to_postgres.py` | ETL: create DB, load CSVs, refresh search index |
| `CSV DATABASE/*.csv` | Portable staged dataset (the 7 tables) |
| `Raw Data/*.pdf` | Original CBIC source documents |
| `app/` | The application & AI layer (see `README_AI_SYSTEM_ARCHITECTURE.md`) |
