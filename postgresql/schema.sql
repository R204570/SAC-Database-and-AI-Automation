CREATE SCHEMA sac;
SET search_path TO sac, public;

CREATE TABLE source_documents (
    source_id TEXT PRIMARY KEY,
    source_name TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_file TEXT,
    remarks TEXT
);

CREATE TABLE revisions (
    revision_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES source_documents(source_id) DEFERRABLE INITIALLY DEFERRED,
    revision_type TEXT NOT NULL,
    revision_label TEXT NOT NULL,
    effective_from DATE,
    effective_to DATE,
    is_current BOOLEAN NOT NULL,
    remarks TEXT
);

CREATE TABLE service_codes (
    node_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES source_documents(source_id) DEFERRABLE INITIALLY DEFERRED,
    revision_id TEXT NOT NULL REFERENCES revisions(revision_id) DEFERRABLE INITIALLY DEFERRED,
    node_level TEXT NOT NULL,
    node_code TEXT NOT NULL UNIQUE,
    parent_node_id TEXT REFERENCES service_codes(node_id) DEFERRABLE INITIALLY DEFERRED,
    parent_node_code TEXT REFERENCES service_codes(node_code) DEFERRABLE INITIALLY DEFERRED,
    node_name TEXT NOT NULL,
    source_pdf TEXT,
    source_page_no INTEGER,
    valid_from DATE,
    valid_to DATE,
    is_current BOOLEAN NOT NULL,
    remarks TEXT
);

CREATE TABLE service_code_notes (
    note_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES source_documents(source_id) DEFERRABLE INITIALLY DEFERRED,
    revision_id TEXT NOT NULL REFERENCES revisions(revision_id) DEFERRABLE INITIALLY DEFERRED,
    node_code TEXT NOT NULL REFERENCES service_codes(node_code) DEFERRABLE INITIALLY DEFERRED,
    note_type TEXT NOT NULL,
    note_text TEXT NOT NULL,
    source_pdf TEXT,
    source_page_no INTEGER,
    valid_from DATE,
    valid_to DATE,
    is_current BOOLEAN NOT NULL
);

CREATE TABLE rate_condition_groups (
    condition_group_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES source_documents(source_id) DEFERRABLE INITIALLY DEFERRED,
    revision_id TEXT NOT NULL REFERENCES revisions(revision_id) DEFERRABLE INITIALLY DEFERRED,
    condition_text TEXT NOT NULL,
    source_pdf TEXT,
    start_page_no INTEGER,
    end_page_no INTEGER,
    valid_from DATE,
    valid_to DATE,
    is_current BOOLEAN NOT NULL,
    remarks TEXT
);

CREATE TABLE rate_entries (
    rate_entry_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES source_documents(source_id) DEFERRABLE INITIALLY DEFERRED,
    revision_id TEXT NOT NULL REFERENCES revisions(revision_id) DEFERRABLE INITIALLY DEFERRED,
    business_key TEXT,
    serial_no TEXT,
    clause_code TEXT,
    scope_text TEXT,
    service_description TEXT,
    cgst_rate TEXT,
    sgst_utgst_rate TEXT,
    igst_rate TEXT,
    condition_group_id TEXT REFERENCES rate_condition_groups(condition_group_id) DEFERRABLE INITIALLY DEFERRED,
    discriminator_type TEXT,
    discriminator_key TEXT,
    discriminator_operator TEXT,
    discriminator_value TEXT,
    source_pdf TEXT,
    source_page_no INTEGER,
    valid_from DATE,
    valid_to DATE,
    is_current BOOLEAN NOT NULL,
    remarks TEXT,
    row_type TEXT NOT NULL
);

CREATE TABLE rate_scopes (
    rate_scope_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES source_documents(source_id) DEFERRABLE INITIALLY DEFERRED,
    revision_id TEXT NOT NULL REFERENCES revisions(revision_id) DEFERRABLE INITIALLY DEFERRED,
    rate_entry_id TEXT NOT NULL REFERENCES rate_entries(rate_entry_id) DEFERRABLE INITIALLY DEFERRED,
    scope_level TEXT NOT NULL,
    scope_code TEXT NOT NULL,
    scope_text TEXT,
    source_pdf TEXT,
    source_page_no INTEGER,
    valid_from DATE,
    valid_to DATE,
    is_current BOOLEAN NOT NULL
);

CREATE TABLE load_warnings (
    warning_id BIGSERIAL PRIMARY KEY,
    table_name TEXT NOT NULL,
    source_key TEXT NOT NULL,
    warning_text TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_service_codes_level ON service_codes(node_level);
CREATE INDEX idx_service_codes_parent_node_code ON service_codes(parent_node_code);
CREATE INDEX idx_service_codes_current ON service_codes(is_current);
CREATE INDEX idx_service_code_notes_node_code ON service_code_notes(node_code);
CREATE INDEX idx_rate_entries_serial_clause ON rate_entries(serial_no, clause_code);
CREATE INDEX idx_rate_entries_current_type ON rate_entries(is_current, row_type);
CREATE INDEX idx_rate_entries_condition_group ON rate_entries(condition_group_id);
CREATE INDEX idx_rate_scopes_rate_entry_id ON rate_scopes(rate_entry_id);
CREATE INDEX idx_rate_scopes_scope_code ON rate_scopes(scope_code);
CREATE INDEX idx_rate_scopes_scope_level ON rate_scopes(scope_level);

CREATE INDEX idx_service_codes_name_trgm
    ON service_codes
    USING gin (lower(node_name) gin_trgm_ops);

CREATE INDEX idx_service_code_notes_text_trgm
    ON service_code_notes
    USING gin (lower(note_text) gin_trgm_ops);

CREATE INDEX idx_rate_entries_description_trgm
    ON rate_entries
    USING gin (lower(service_description) gin_trgm_ops);

CREATE VIEW active_service_codes AS
SELECT *
FROM service_codes
WHERE is_current;

CREATE VIEW active_rate_entries AS
SELECT *
FROM rate_entries
WHERE is_current
  AND row_type = 'rate_entry';

CREATE VIEW resolved_rate_entries AS
SELECT
    re.rate_entry_id,
    re.business_key,
    re.serial_no,
    re.clause_code,
    re.scope_text,
    re.service_description,
    re.cgst_rate,
    re.sgst_utgst_rate,
    re.igst_rate,
    re.condition_group_id,
    cg.condition_text,
    re.discriminator_type,
    re.discriminator_key,
    re.discriminator_operator,
    re.discriminator_value,
    rs.rate_scope_id,
    rs.scope_level,
    rs.scope_code,
    rs.scope_text AS applied_scope_text,
    re.valid_from,
    re.valid_to,
    re.is_current,
    re.remarks
FROM rate_entries re
LEFT JOIN rate_condition_groups cg
    ON cg.condition_group_id = re.condition_group_id
LEFT JOIN rate_scopes rs
    ON rs.rate_entry_id = re.rate_entry_id
WHERE re.row_type = 'rate_entry';

CREATE MATERIALIZED VIEW service_code_search_documents AS
WITH RECURSIVE walk AS (
    SELECT
        sc.node_code AS leaf_code,
        sc.node_code AS current_code,
        sc.parent_node_code
    FROM service_codes sc
    WHERE sc.is_current

    UNION ALL

    SELECT
        walk.leaf_code,
        parent.node_code AS current_code,
        parent.parent_node_code
    FROM walk
    JOIN service_codes parent
        ON parent.node_code = walk.parent_node_code
),
heading_match AS (
    SELECT DISTINCT ON (walk.leaf_code)
        walk.leaf_code,
        walk.current_code AS heading_code
    FROM walk
    JOIN service_codes sc
        ON sc.node_code = walk.current_code
    WHERE sc.node_level = 'heading'
    ORDER BY walk.leaf_code, walk.current_code
),
note_rollup AS (
    SELECT
        sc.node_code,
        sc.node_name,
        sc.node_level,
        hm.heading_code,
        heading.node_name AS heading_name,
        COUNT(sn.note_id) AS note_count,
        COALESCE(string_agg(sn.note_text, E'\n' ORDER BY sn.note_id), '') AS note_text
    FROM service_codes sc
    LEFT JOIN heading_match hm
        ON hm.leaf_code = sc.node_code
    LEFT JOIN service_codes heading
        ON heading.node_code = hm.heading_code
    LEFT JOIN service_code_notes sn
        ON sn.node_code = sc.node_code
       AND sn.is_current
    WHERE sc.is_current
    GROUP BY
        sc.node_code,
        sc.node_name,
        sc.node_level,
        hm.heading_code,
        heading.node_name
)
SELECT
    node_code,
    node_name,
    node_level,
    heading_code,
    heading_name,
    note_count,
    note_text,
    trim(concat_ws(' ', node_code, node_name, heading_code, heading_name, note_text)) AS search_text,
    to_tsvector(
        'simple',
        unaccent(trim(concat_ws(' ', node_code, node_name, heading_code, heading_name, note_text)))
    ) AS search_vector
FROM note_rollup;

CREATE UNIQUE INDEX idx_service_code_search_documents_code
    ON service_code_search_documents(node_code);

CREATE INDEX idx_service_code_search_documents_heading
    ON service_code_search_documents(heading_code);

CREATE INDEX idx_service_code_search_documents_vector
    ON service_code_search_documents
    USING gin (search_vector);

CREATE INDEX idx_service_code_search_documents_text_trgm
    ON service_code_search_documents
    USING gin (lower(search_text) gin_trgm_ops);
