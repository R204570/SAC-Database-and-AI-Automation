from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import psycopg2
from psycopg2 import sql
from psycopg2.extras import execute_values


ROOT = Path(__file__).resolve().parent.parent
SCHEMA_SQL = Path(__file__).resolve().with_name("schema.sql")


@dataclass(frozen=True)
class WarningRow:
    table_name: str
    source_key: str
    warning_text: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create and load the SAC PostgreSQL database.")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=5433)
    parser.add_argument("--user", default="postgres")
    parser.add_argument("--password", default="Admin@123")
    parser.add_argument("--admin-db", default="postgres")
    parser.add_argument("--database", default="postgresql")
    parser.add_argument("--schema", default="sac")
    return parser.parse_args()


def read_csv_rows(filename: str) -> list[dict[str, str]]:
    with (ROOT / filename).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_bool(value: str) -> bool | None:
    value = (value or "").strip()
    if not value:
        return None
    return value.upper() == "TRUE"


def parse_int(value: str) -> int | None:
    value = (value or "").strip()
    if not value:
        return None
    return int(value)


def parse_text(value: str) -> str | None:
    value = (value or "").strip()
    return value or None


def parse_date(value: str) -> datetime.date | None:
    value = (value or "").strip()
    if not value:
        return None
    return datetime.strptime(value, "%d-%m-%Y").date()


def normalize(value: str) -> str | None:
    value = (value or "").strip()
    return value or None


def create_database(args: argparse.Namespace) -> None:
    conn = psycopg2.connect(
        host=args.host,
        port=args.port,
        user=args.user,
        password=args.password,
        dbname=args.admin_db,
    )
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (args.database,))
            exists = cur.fetchone() is not None
            if not exists:
                cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(args.database)))
    finally:
        conn.close()


def connect_target(args: argparse.Namespace):
    return psycopg2.connect(
        host=args.host,
        port=args.port,
        user=args.user,
        password=args.password,
        dbname=args.database,
    )


def prepare_database(conn, schema_name: str) -> None:
    conn.autocommit = False
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
        cur.execute("CREATE EXTENSION IF NOT EXISTS unaccent")
        cur.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema_name)))
        ddl = SCHEMA_SQL.read_text(encoding="utf-8")
        cur.execute(ddl)
    conn.commit()


def insert_rows(
    conn,
    table_name: str,
    columns: list[str],
    rows: Iterable[tuple],
) -> None:
    rows = list(rows)
    if not rows:
        return
    query = sql.SQL("INSERT INTO sac.{} ({}) VALUES %s").format(
        sql.Identifier(table_name),
        sql.SQL(", ").join(sql.Identifier(col) for col in columns),
    )
    with conn.cursor() as cur:
        execute_values(cur, query.as_string(conn), rows, page_size=500)


def load_source_documents(conn) -> None:
    rows = read_csv_rows("sac_source_documents.csv")
    payload = [
        (
            row["source_id"],
            row["source_name"],
            row["source_type"],
            normalize(row["source_file"]),
            normalize(row["remarks"]),
        )
        for row in rows
    ]
    insert_rows(
        conn,
        "source_documents",
        ["source_id", "source_name", "source_type", "source_file", "remarks"],
        payload,
    )


def load_revisions(conn) -> None:
    rows = read_csv_rows("sac_revisions.csv")
    payload = [
        (
            row["revision_id"],
            row["source_id"],
            row["revision_type"],
            row["revision_label"],
            parse_date(row["effective_from"]),
            parse_date(row["effective_to"]),
            parse_bool(row["is_current"]),
            normalize(row["remarks"]),
        )
        for row in rows
    ]
    insert_rows(
        conn,
        "revisions",
        [
            "revision_id",
            "source_id",
            "revision_type",
            "revision_label",
            "effective_from",
            "effective_to",
            "is_current",
            "remarks",
        ],
        payload,
    )


def load_service_codes(conn) -> None:
    rows = read_csv_rows("sac_service_codes.csv")
    payload = [
        (
            row["node_id"],
            row["source_id"],
            row["revision_id"],
            row["node_level"],
            row["node_code"],
            normalize(row["parent_node_id"]),
            normalize(row["parent_node_code"]),
            row["node_name"],
            normalize(row["source_pdf"]),
            parse_int(row["source_page_no"]),
            parse_date(row["valid_from"]),
            parse_date(row["valid_to"]),
            parse_bool(row["is_current"]),
            normalize(row["remarks"]),
        )
        for row in rows
    ]
    insert_rows(
        conn,
        "service_codes",
        [
            "node_id",
            "source_id",
            "revision_id",
            "node_level",
            "node_code",
            "parent_node_id",
            "parent_node_code",
            "node_name",
            "source_pdf",
            "source_page_no",
            "valid_from",
            "valid_to",
            "is_current",
            "remarks",
        ],
        payload,
    )


def load_service_code_notes(conn) -> None:
    rows = read_csv_rows("sac_service_code_notes.csv")
    payload = [
        (
            row["note_id"],
            row["source_id"],
            row["revision_id"],
            row["node_code"],
            row["note_type"],
            row["note_text"],
            normalize(row["source_pdf"]),
            parse_int(row["source_page_no"]),
            parse_date(row["valid_from"]),
            parse_date(row["valid_to"]),
            parse_bool(row["is_current"]),
        )
        for row in rows
    ]
    insert_rows(
        conn,
        "service_code_notes",
        [
            "note_id",
            "source_id",
            "revision_id",
            "node_code",
            "note_type",
            "note_text",
            "source_pdf",
            "source_page_no",
            "valid_from",
            "valid_to",
            "is_current",
        ],
        payload,
    )


def load_rate_condition_groups(conn) -> None:
    rows = read_csv_rows("sac_rate_condition_groups.csv")
    payload = [
        (
            row["condition_group_id"],
            row["source_id"],
            row["revision_id"],
            row["condition_text"],
            normalize(row["source_pdf"]),
            parse_int(row["start_page_no"]),
            parse_int(row["end_page_no"]),
            parse_date(row["valid_from"]),
            parse_date(row["valid_to"]),
            parse_bool(row["is_current"]),
            normalize(row["remarks"]),
        )
        for row in rows
    ]
    insert_rows(
        conn,
        "rate_condition_groups",
        [
            "condition_group_id",
            "source_id",
            "revision_id",
            "condition_text",
            "source_pdf",
            "start_page_no",
            "end_page_no",
            "valid_from",
            "valid_to",
            "is_current",
            "remarks",
        ],
        payload,
    )


def load_rate_entries(conn) -> set[str]:
    rows = read_csv_rows("sac_rate_entries.csv")
    payload = [
        (
            row["rate_entry_id"],
            row["source_id"],
            row["revision_id"],
            normalize(row["business_key"]),
            parse_text(row["serial_no"]),
            normalize(row["clause_code"]),
            normalize(row["scope_text"]),
            normalize(row["service_description"]),
            normalize(row["cgst_rate"]),
            normalize(row["sgst_utgst_rate"]),
            normalize(row["igst_rate"]),
            normalize(row["condition_group_id"]),
            normalize(row["discriminator_type"]),
            normalize(row["discriminator_key"]),
            normalize(row["discriminator_operator"]),
            normalize(row["discriminator_value"]),
            normalize(row["source_pdf"]),
            parse_int(row["source_page_no"]),
            parse_date(row["valid_from"]),
            parse_date(row["valid_to"]),
            parse_bool(row["is_current"]),
            normalize(row["remarks"]),
            row["row_type"],
        )
        for row in rows
    ]
    insert_rows(
        conn,
        "rate_entries",
        [
            "rate_entry_id",
            "source_id",
            "revision_id",
            "business_key",
            "serial_no",
            "clause_code",
            "scope_text",
            "service_description",
            "cgst_rate",
            "sgst_utgst_rate",
            "igst_rate",
            "condition_group_id",
            "discriminator_type",
            "discriminator_key",
            "discriminator_operator",
            "discriminator_value",
            "source_pdf",
            "source_page_no",
            "valid_from",
            "valid_to",
            "is_current",
            "remarks",
            "row_type",
        ],
        payload,
    )
    return {row["rate_entry_id"] for row in rows}


def expand_rate_scope_rows(
    rows: list[dict[str, str]],
    rate_entry_ids: set[str],
) -> tuple[list[dict[str, str]], list[WarningRow]]:
    expanded: list[dict[str, str]] = []
    warnings: list[WarningRow] = []
    for row in rows:
        rate_entry_id = row["rate_entry_id"]
        if rate_entry_id in rate_entry_ids:
            expanded.append(row)
            continue

        alternates = sorted(candidate for candidate in rate_entry_ids if candidate.startswith(rate_entry_id))
        if alternates:
            for idx, alternate in enumerate(alternates):
                clone = dict(row)
                suffix = chr(ord("A") + idx)
                clone["rate_scope_id"] = f"{row['rate_scope_id']}{suffix}"
                clone["rate_entry_id"] = alternate
                expanded.append(clone)
            warnings.append(
                WarningRow(
                    table_name="rate_scopes",
                    source_key=row["rate_scope_id"],
                    warning_text=(
                        f"Expanded orphan scope {row['rate_scope_id']} from {rate_entry_id} "
                        f"to {', '.join(alternates)} during load."
                    ),
                )
            )
            continue

        raise ValueError(
            f"rate_scopes row {row['rate_scope_id']} references missing rate_entry_id {rate_entry_id}"
        )
    return expanded, warnings


def load_rate_scopes(conn, rate_entry_ids: set[str]) -> list[WarningRow]:
    rows = read_csv_rows("sac_rate_scopes.csv")
    expanded_rows, warnings = expand_rate_scope_rows(rows, rate_entry_ids)
    payload = [
        (
            row["rate_scope_id"],
            row["source_id"],
            row["revision_id"],
            row["rate_entry_id"],
            row["scope_level"],
            row["scope_code"],
            normalize(row["scope_text"]),
            normalize(row["source_pdf"]),
            parse_int(row["source_page_no"]),
            parse_date(row["valid_from"]),
            parse_date(row["valid_to"]),
            parse_bool(row["is_current"]),
        )
        for row in expanded_rows
    ]
    insert_rows(
        conn,
        "rate_scopes",
        [
            "rate_scope_id",
            "source_id",
            "revision_id",
            "rate_entry_id",
            "scope_level",
            "scope_code",
            "scope_text",
            "source_pdf",
            "source_page_no",
            "valid_from",
            "valid_to",
            "is_current",
        ],
        payload,
    )
    return warnings


def load_warnings(conn, warnings: list[WarningRow]) -> None:
    if not warnings:
        return
    payload = [(w.table_name, w.source_key, w.warning_text) for w in warnings]
    insert_rows(conn, "load_warnings", ["table_name", "source_key", "warning_text"], payload)


def fetch_counts(conn) -> dict[str, int]:
    tables = [
        "source_documents",
        "revisions",
        "service_codes",
        "service_code_notes",
        "rate_entries",
        "rate_condition_groups",
        "rate_scopes",
        "load_warnings",
        "service_code_search_documents",
    ]
    counts: dict[str, int] = {}
    with conn.cursor() as cur:
        for table in tables:
            cur.execute(sql.SQL("SELECT COUNT(*) FROM sac.{}").format(sql.Identifier(table)))
            counts[table] = cur.fetchone()[0]
    return counts


def main() -> None:
    args = parse_args()
    create_database(args)

    conn = connect_target(args)
    try:
        prepare_database(conn, args.schema)
        load_source_documents(conn)
        load_revisions(conn)
        load_service_codes(conn)
        load_service_code_notes(conn)
        load_rate_condition_groups(conn)
        rate_entry_ids = load_rate_entries(conn)
        warnings = load_rate_scopes(conn, rate_entry_ids)
        load_warnings(conn, warnings)

        with conn.cursor() as cur:
            cur.execute("REFRESH MATERIALIZED VIEW sac.service_code_search_documents")
        conn.commit()

        counts = fetch_counts(conn)
        print(f"Database loaded: {args.database}")
        for table_name, count in counts.items():
            print(f"{table_name}: {count}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
