from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import psycopg2
from psycopg2.extras import RealDictCursor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class SearchDocument:
    node_code: str
    node_name: str
    node_level: str
    heading_code: str | None
    heading_name: str | None
    note_count: int
    note_text: str
    search_text: str
    section_code: str | None


class LocalSacSearchEngine:
    def __init__(self, dsn: dict[str, Any]) -> None:
        self.dsn = dsn
        self.documents = self._load_documents()
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.document_matrix = self.vectorizer.fit_transform(
            [doc.search_text or doc.node_name for doc in self.documents]
        )

    def _connect(self):
        return psycopg2.connect(cursor_factory=RealDictCursor, **self.dsn)

    def _load_documents(self) -> list[SearchDocument]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    node_code,
                    node_name,
                    node_level,
                    heading_code,
                    heading_name,
                    note_count,
                    note_text,
                    search_text
                FROM sac.service_code_search_documents
                WHERE node_level = 'service_code'
                ORDER BY node_code
                """
            )
            rows = cur.fetchall()
        return [
            SearchDocument(
                node_code=row["node_code"],
                node_name=row["node_name"],
                node_level=row["node_level"],
                heading_code=row["heading_code"],
                heading_name=row["heading_name"],
                note_count=row["note_count"],
                note_text=row["note_text"] or "",
                search_text=row["search_text"] or "",
                section_code=infer_section_code(row["heading_code"]),
            )
            for row in rows
        ]

    def build_form_context(self, payload: dict[str, Any]) -> dict[str, Any]:
        service = payload.get("service", {}) or {}
        classification = payload.get("classification", {}) or {}
        professional = payload.get("professional", {}) or {}

        context = {
            "service_description": service.get("description", "").strip(),
            "section_code": classification.get("section_code"),
            "section_name": classification.get("section_name"),
            "recipient_type": classification.get("recipient_type"),
            "composite_nature": classification.get("composite_nature"),
            "selected_discriminators": payload.get("discriminators", []) or [],
            "compliance_checks": payload.get("compliance_checks", []) or [],
            "known_service_code": professional.get("known_service_code"),
            "effective_date": professional.get("effective_date"),
            "notification_serial": professional.get("notification_serial"),
            "turnover_band": professional.get("turnover_band"),
            "ongoing_project_option": professional.get("ongoing_project_option"),
            "aar_ruling": professional.get("aar_ruling"),
            "additional_notes": payload.get("notes", ""),
        }
        return {key: value for key, value in context.items() if value not in ("", None, [], {})}

    def extract_facts(self, payload: dict[str, Any], query_text: str | None = None) -> dict[str, Any]:
        return extract_facts(payload, query_text or build_query_text(payload))

    def search_candidates(
        self,
        query_text: str,
        *,
        section_code: str | None = None,
        known_code: str | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if known_code:
            exact = [doc for doc in self.documents if doc.node_code == known_code]
            if exact:
                return [serialize_candidate(doc, 1.0, "exact_code") for doc in exact]

        if not query_text.strip():
            return []

        query_vector = self.vectorizer.transform([query_text])
        scores = cosine_similarity(query_vector, self.document_matrix).ravel()

        ranked: list[tuple[float, SearchDocument]] = []
        query_lower = query_text.lower()
        for score, doc in zip(scores, self.documents):
            boosted_score = float(score)
            if section_code and section_code != "0" and doc.section_code == section_code:
                boosted_score += 0.12
            boosted_score += candidate_keyword_boost(doc, query_lower)
            ranked.append((boosted_score, doc))

        ranked.sort(key=lambda item: item[0], reverse=True)
        return [serialize_candidate(doc, score, "tfidf_plus_rules") for score, doc in ranked[:top_k]]

    def get_service_context(self, node_code: str) -> dict[str, Any] | None:
        document = next((doc for doc in self.documents if doc.node_code == node_code), None)
        if not document:
            return None

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT note_type, note_text, source_page_no
                FROM sac.service_code_notes
                WHERE node_code = %s
                  AND is_current = TRUE
                ORDER BY note_id
                """,
                (node_code,),
            )
            notes = [dict(row) for row in cur.fetchall()]

        return {
            "node_code": document.node_code,
            "node_name": document.node_name,
            "heading_code": document.heading_code,
            "heading_name": document.heading_name,
            "section_code": document.section_code,
            "note_count": document.note_count,
            "note_text": document.note_text,
            "notes": notes,
        }

    def get_rate_options(self, heading_code: str | None) -> list[dict[str, Any]]:
        if not heading_code:
            return []

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    rate_entry_id,
                    business_key,
                    serial_no,
                    clause_code,
                    scope_code,
                    scope_level,
                    service_description,
                    cgst_rate,
                    sgst_utgst_rate,
                    igst_rate,
                    condition_group_id,
                    condition_text,
                    discriminator_type,
                    discriminator_key,
                    discriminator_operator,
                    discriminator_value,
                    remarks
                FROM sac.resolved_rate_entries
                WHERE is_current = TRUE
                  AND (
                        (scope_level = 'heading' AND scope_code = %s)
                     OR (scope_level = 'chapter' AND scope_code = '99')
                  )
                ORDER BY rate_entry_id
                """,
                (heading_code,),
            )
            return [dict(row) for row in cur.fetchall()]

    def evaluate_rate_options(
        self,
        query_text: str,
        rates: list[dict[str, Any]],
        facts: dict[str, Any],
        context_text: str = "",
    ) -> list[dict[str, Any]]:
        return rank_rate_entries(query_text, rates, facts, context_text)

    def search(self, payload: dict[str, Any], top_k: int = 5) -> dict[str, Any]:
        query_text = build_query_text(payload)
        form_context = self.build_form_context(payload)
        facts = self.extract_facts(payload, query_text)

        known_code = (
            payload.get("professional", {}).get("known_service_code", "").strip()
            if payload.get("professional")
            else ""
        )
        if not query_text and not known_code:
            return {
                "status": "no_match",
                "message": "Add a service description or known service code to search the SAC database.",
                "query_text": query_text,
                "form_context": form_context,
                "facts": facts,
                "candidates": [],
                "rates": [],
                "recommended_result": None,
            }

        section_code = (payload.get("classification", {}) or {}).get("section_code", "")
        candidates = self.search_candidates(
            query_text,
            section_code=section_code,
            known_code=known_code,
            top_k=top_k,
        )
        if not candidates:
            return {
                "status": "no_match",
                "message": "No SAC candidates were found for the supplied payload.",
                "query_text": query_text,
                "form_context": form_context,
                "facts": facts,
                "candidates": [],
                "rates": [],
                "recommended_result": None,
            }

        primary = candidates[0]
        primary_doc = next(
            (doc for doc in self.documents if doc.node_code == primary["node_code"]),
            None,
        )
        context_text = primary_doc.note_text if primary_doc else ""
        rates = self.get_rate_options(primary["heading_code"])
        ranked_rates = self.evaluate_rate_options(query_text, rates, facts, context_text)
        recommended = pick_recommended_result(primary, ranked_rates)
        missing_facts = sorted(
            {
                missing
                for rate in ranked_rates
                for missing in rate.get("missing_facts", [])
            }
        )

        status = (
            "resolved"
            if recommended
            and recommended.get("match_status") == "match"
            and not recommended.get("missing_facts")
            else "needs_more_info"
        )

        return {
            "status": status,
            "query_text": query_text,
            "form_context": form_context,
            "facts": facts,
            "candidates": candidates,
            "rates": ranked_rates,
            "recommended_result": recommended,
            "possible_rate_outcomes": build_rate_outcomes(primary, ranked_rates),
            "missing_facts": missing_facts,
        }

    def apply_rate_choice(
        self,
        deterministic: dict[str, Any],
        rate_entry_id: str,
        *,
        missing_facts: list[str] | None = None,
    ) -> dict[str, Any]:
        """Re-compose a deterministic result around an externally chosen rate row
        (e.g. one selected by the LLM). The chosen row is promoted to the top of
        the ranking and the recommended result / possible outcomes are rebuilt
        through the same helpers the deterministic path uses, so the response
        stays internally consistent. Returns the result unchanged if the chosen
        rate_entry_id is not part of the candidate set.
        """
        rates = deterministic.get("rates") or []
        chosen = next((rate for rate in rates if rate["rate_entry_id"] == rate_entry_id), None)
        if not chosen:
            return deterministic

        missing = list(missing_facts) if missing_facts is not None else list(chosen.get("missing_facts") or [])
        top_score = max((rate.get("score", 0) for rate in rates), default=0)
        chosen["score"] = top_score + 1.0
        chosen["match_status"] = "needs_more_info" if missing else "match"
        chosen["missing_facts"] = missing
        rates.sort(key=lambda rate: rate.get("score", 0), reverse=True)

        candidates = deterministic.get("candidates") or []
        primary = candidates[0] if candidates else None

        deterministic["rates"] = rates
        if primary:
            deterministic["recommended_result"] = pick_recommended_result(primary, rates)
            deterministic["possible_rate_outcomes"] = build_rate_outcomes(primary, rates)
        deterministic["missing_facts"] = sorted(set(missing))
        deterministic["status"] = "needs_more_info" if missing else "resolved"
        return deterministic


def build_query_text(payload: dict[str, Any]) -> str:
    parts = []
    service = payload.get("service", {})
    classification = payload.get("classification", {})
    professional = payload.get("professional", {})

    if service.get("description"):
        parts.append(service["description"])
    if classification.get("section_name"):
        parts.append(classification["section_name"])
    if classification.get("recipient_type"):
        parts.append(classification["recipient_type"])
    if classification.get("composite_nature"):
        parts.append(classification["composite_nature"])
    if payload.get("discriminators"):
        parts.append(" ".join(payload["discriminators"]))
    if payload.get("notes"):
        parts.append(payload["notes"])
    if professional.get("notification_serial"):
        parts.append(professional["notification_serial"])
    if professional.get("ongoing_project_option"):
        parts.append(professional["ongoing_project_option"])

    return " ".join(part.strip() for part in parts if part and str(part).strip())


def infer_section_code(heading_code: str | None) -> str | None:
    if not heading_code or len(heading_code) < 4:
        return None
    number = int(heading_code[:4])
    if number == 9954:
        return "5"
    if 9961 <= number <= 9969:
        return "6"
    if 9971 <= number <= 9973:
        return "7"
    if 9981 <= number <= 9989:
        return "8"
    if 9991 <= number <= 9999:
        return "9"
    return None


def serialize_candidate(doc: SearchDocument, score: float, source: str) -> dict[str, Any]:
    return {
        "node_code": doc.node_code,
        "node_name": doc.node_name,
        "heading_code": doc.heading_code,
        "heading_name": doc.heading_name,
        "section_code": doc.section_code,
        "score": round(score, 4),
        "score_source": source,
        "note_count": doc.note_count,
    }


def candidate_keyword_boost(doc: SearchDocument, query_text: str) -> float:
    doc_text = f"{doc.node_name} {doc.note_text} {doc.search_text}".lower()
    boost = lexical_overlap_score(query_text, doc_text, max_terms=6, per_term=0.018)
    food_service_terms = ("cater", "food", "restaurant", "beverage", "canteen", "cafeteria")

    event_terms = (
        "event",
        "events",
        "function",
        "functions",
        "occasion",
        "occasional",
        "marriage",
        "wedding",
        "exhibition",
        "outdoor",
        "indoor",
        "hall",
    )
    transport_terms = ("train", "trains", "flight", "flights", "railway", "irctc", "airline")

    if "cater" in query_text:
        if "cater" in doc_text:
            boost += 0.05
        if any(term in query_text for term in event_terms) and any(term in doc_text for term in event_terms):
            boost += 0.16
        if any(term in query_text for term in transport_terms) and any(term in doc_text for term in transport_terms):
            boost += 0.14
        if any(term in query_text for term in event_terms) and "ongoing basis" in doc_text:
            boost -= 0.05

    if any(term in query_text for term in ("cater", "food")):
        if any(term in doc_text for term in food_service_terms):
            boost += 0.06
        elif doc.heading_code == "9963":
            boost += 0.04
        else:
            boost -= 0.08

    return boost


def extract_facts(payload: dict[str, Any], query_text: str) -> dict[str, Any]:
    facts = {}
    provided_facts = payload.get("facts", {}) or {}
    for key, value in provided_facts.items():
        if value not in ("", None):
            facts[key] = value

    text = query_text.lower()

    if "standalone" in text or "non-specified premises" in text or "not in specified premises" in text:
        facts.setdefault("premises_category", "ordinary_premises")
    if "specified premises" in text:
        facts.setdefault("premises_category", "specified_premises")
    if "restaurant" in text and "cater" not in text:
        facts.setdefault("service_type", "restaurant_service")
    if any(term in text for term in ("outdoor cater", "catering")) and any(
        term in text
        for term in (
            "venue rental",
            "renting of premises",
            "marriage hall",
            "convention center",
            "club",
            "pandal",
            "shamiana",
            "banquet hall",
        )
    ):
        facts.setdefault("service_type", "outdoor_catering_with_venue_rental")
    elif any(term in text for term in ("outdoor cater", "catering")) and any(
        term in text
        for term in (
            "event",
            "events",
            "function",
            "functions",
            "occasion",
            "occasional",
            "marriage",
            "wedding",
            "exhibition",
            "customer hosting the event",
            "location given by our customer",
            "place suggested by our customers",
            "outdoor",
            "indoor",
        )
    ):
        facts.setdefault("service_type", "outdoor_catering")
    if "railway" in text or "irctc" in text:
        facts.setdefault("supplier_category", "irctc")
    if "economy" in text:
        facts.setdefault("travel_class", "economy")
    if "air" in text or "airline" in text:
        facts.setdefault("transport_mode", "air")
    if "rail" in text or "train" in text:
        facts.setdefault("transport_mode", "rail")
    if "ropeway" in text:
        facts.setdefault("transport_mode", "ropeway")
    if "vessel" in text or "ship" in text:
        facts.setdefault("transport_mode", "vessel")
    if "fuel included" in text:
        facts.setdefault("fuel_included_in_fare", "TRUE")
    if "gta" in text and "forward charge" in text:
        facts.setdefault("gta_opts_to_pay_gst", "TRUE")
    if "gta" in text and "reverse charge" in text:
        facts.setdefault("gta_opts_to_pay_gst", "FALSE")
    if "below threshold" in text:
        facts.setdefault("turnover_band", "below_threshold")

    professional = payload.get("professional", {}) or {}
    for key in (
        "turnover_band",
        "effective_date",
        "known_service_code",
    ):
        if professional.get(key):
            facts.setdefault(key, professional.get(key))

    return facts


def build_clause_family_info(rates: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Group rate rows that are sibling sub-clauses of the same notification entry
    (same serial_no) and, for each clause, compute the terms that make it distinct
    from its siblings.

    A clause is treated as the family's *residual* (default) rate when it carries
    no distinctive terms or its text is an explicit "... other than (i)/(ia) above
    ..." catch-all. Singleton families (one clause) are ignored — there is nothing
    to disambiguate.
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for rate in rates:
        serial = str(rate.get("serial_no") or "").strip()
        clause = str(rate.get("clause_code") or "").strip()
        if not serial or not clause:
            continue
        groups.setdefault(serial, []).append(rate)

    info: dict[str, dict[str, Any]] = {}
    for serial, members in groups.items():
        if len(members) < 2:
            continue

        term_map = {
            member["rate_entry_id"]: meaningful_terms(member.get("service_description") or "")
            for member in members
        }
        for member in members:
            rate_entry_id = member["rate_entry_id"]
            sibling_terms: set[str] = set()
            for other_id, terms in term_map.items():
                if other_id != rate_entry_id:
                    sibling_terms |= terms
            distinctive = term_map[rate_entry_id] - sibling_terms

            description = (member.get("service_description") or "").lower()
            is_residual = not distinctive or ("other than" in description and "above" in description)

            info[rate_entry_id] = {
                "serial_no": serial,
                "distinctive_terms": distinctive,
                "is_residual": is_residual,
            }
    return info


def rank_rate_entries(
    query_text: str,
    rates: list[dict[str, Any]],
    facts: dict[str, Any],
    context_text: str = "",
) -> list[dict[str, Any]]:
    if not rates:
        return []

    descriptions = [rate.get("service_description") or "" for rate in rates]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform(descriptions + [query_text or "service"])
    similarities = cosine_similarity(matrix[-1], matrix[:-1]).ravel()

    # Sibling sub-clauses of the same notification entry (same serial_no) often
    # share an identical generic prefix and have no discriminators, so plain text
    # similarity cannot tell them apart. Resolve them by their *distinctive* words:
    # a specific clause only wins when the service actually mentions its distinctive
    # terms; otherwise the residual ("... other than (i)/(ia) above ...") clause is
    # the default rate for the family.
    family_info = build_clause_family_info(rates)
    match_terms = meaningful_terms(f"{query_text} {context_text}")
    matched_specific_serials = {
        info["serial_no"]
        for info in family_info.values()
        if not info["is_residual"] and (info["distinctive_terms"] & match_terms)
    }

    ranked = []
    for rate, similarity in zip(rates, similarities):
        outcome = evaluate_discriminator(rate, facts)
        score = float(similarity)
        has_discriminator = bool((rate.get("discriminator_key") or "").strip() and (rate.get("discriminator_operator") or "").strip())
        matched_checks = sum(1 for check in outcome["checks"] if check.get("result") == "match")
        missing_checks = sum(1 for check in outcome["checks"] if check.get("result") == "missing")
        scope_level = rate.get("scope_level")
        igst_rate = str(rate.get("igst_rate") or "").strip().lower()

        if scope_level == "heading":
            score += 0.15
        elif scope_level == "chapter":
            score -= 0.12

        if has_discriminator:
            score += 0.03

        score += matched_checks * 0.14
        score += lexical_overlap_score(query_text, rate.get("service_description") or "", max_terms=5, per_term=0.028)

        if outcome["status"] == "match":
            score += 0.12 if has_discriminator else 0.02
        elif outcome["status"] == "needs_more_info":
            score += 0.02
            score -= min(missing_checks, 3) * 0.015
        else:
            score -= 0.3

        if scope_level == "chapter" and not has_discriminator and igst_rate == "nil":
            score -= 0.18

        if scope_level == "chapter" and float(similarity) < 0.12:
            score -= 0.08

        family = family_info.get(rate["rate_entry_id"])
        if family:
            if family["is_residual"]:
                # Default rate for the family — unless a more specific sibling
                # clause was explicitly matched by the service description.
                if family["serial_no"] not in matched_specific_serials:
                    score += 0.5
                else:
                    score -= 0.1
            elif family["distinctive_terms"] & match_terms:
                # Specific clause whose distinctive words appear in the service.
                score += 0.5
            else:
                # Specific carve-out that does not apply to this service.
                score -= 0.6

        ranked.append(
            {
                "rate_entry_id": rate["rate_entry_id"],
                "business_key": rate.get("business_key"),
                "serial_no": rate.get("serial_no"),
                "clause_code": rate.get("clause_code"),
                "scope_code": rate.get("scope_code"),
                "scope_level": rate.get("scope_level"),
                "service_description": rate.get("service_description"),
                "cgst_rate": rate.get("cgst_rate"),
                "sgst_utgst_rate": rate.get("sgst_utgst_rate"),
                "igst_rate": rate.get("igst_rate"),
                "condition_group_id": rate.get("condition_group_id"),
                "condition_text": rate.get("condition_text"),
                "discriminator_key": rate.get("discriminator_key"),
                "discriminator_operator": rate.get("discriminator_operator"),
                "discriminator_value": rate.get("discriminator_value"),
                "match_status": outcome["status"],
                "missing_facts": outcome["missing_facts"],
                "evaluation": outcome["checks"],
                "compliance_summary": build_compliance_summary(rate),
                "score": round(score, 4),
            }
        )

    ranked.sort(key=lambda row: row["score"], reverse=True)
    return ranked


def evaluate_discriminator(rate: dict[str, Any], facts: dict[str, Any]) -> dict[str, Any]:
    key_text = (rate.get("discriminator_key") or "").strip()
    op_text = (rate.get("discriminator_operator") or "").strip()
    value_text = (rate.get("discriminator_value") or "").strip()

    if not key_text or not op_text:
        return {"status": "match", "missing_facts": [], "checks": []}

    keys = key_text.split("|")
    ops = op_text.split("|")
    values = value_text.split("|") if len(keys) > 1 or len(ops) > 1 else [value_text]

    checks = []
    missing_facts = []
    failed = False

    for index, key in enumerate(keys):
        op = ops[index] if index < len(ops) else ops[-1]
        raw_value = values[index] if index < len(values) else values[-1]
        actual = facts.get(key)

        if actual in (None, ""):
            missing_facts.append(key)
            checks.append(
                {
                    "key": key,
                    "operator": op,
                    "expected": raw_value,
                    "actual": None,
                    "result": "missing",
                }
            )
            continue

        passed = compare_value(actual, op, raw_value)
        checks.append(
            {
                "key": key,
                "operator": op,
                "expected": raw_value,
                "actual": actual,
                "result": "match" if passed else "mismatch",
            }
        )
        if not passed:
            failed = True

    if failed:
        return {"status": "excluded", "missing_facts": missing_facts, "checks": checks}
    if missing_facts:
        return {"status": "needs_more_info", "missing_facts": missing_facts, "checks": checks}
    return {"status": "match", "missing_facts": [], "checks": checks}


def compare_value(actual: Any, operator: str, expected: str) -> bool:
    actual_text = str(actual).strip().lower()
    expected_text = expected.strip().lower()

    if operator == "eq":
        return actual_text == expected_text
    if operator == "not_eq":
        return actual_text != expected_text
    if operator == "in":
        delimiter = ";" if ";" in expected else "|"
        return actual_text in [item.strip().lower() for item in expected.split(delimiter)]
    if operator == "lte":
        return float(actual) <= float(expected)
    if operator == "gt":
        return float(actual) > float(expected)
    return False


def build_compliance_summary(rate: dict[str, Any]) -> dict[str, str]:
    condition_text = (rate.get("condition_text") or "").lower()
    remarks_text = (rate.get("remarks") or "").lower()
    igst_rate = str(rate.get("igst_rate") or "").strip()

    itc = "not_stated"
    if "with itc" in remarks_text or "itc allowed" in remarks_text:
        itc = "potentially_available"
    elif "no itc" in remarks_text or "without itc" in remarks_text:
        itc = "blocked"
    elif "credit of input tax" in condition_text and (
        "has not been taken" in condition_text or "shall not take credit" in condition_text
    ):
        itc = "blocked"
    elif igst_rate not in ("", "Nil", "nil"):
        itc = "potentially_available"

    exemption = "nil_rated" if igst_rate.lower() == "nil" else "taxable"

    return {
        "itc": itc,
        "exemption": exemption,
        "rcm": "not_encoded_in_dataset",
        "place_of_supply": "not_encoded_in_dataset",
    }


def build_rate_outcomes(primary: dict[str, Any], rates: list[dict[str, Any]], max_options: int = 3) -> list[dict[str, Any]]:
    outcomes: list[dict[str, Any]] = []
    added_rate_ids: set[str] = set()
    top_heading_score = next(
        (rate["score"] for rate in rates if rate["match_status"] != "excluded" and rate.get("scope_level") == "heading"),
        None,
    )
    families_to_expand: set[str] = set()

    for rate in rates:
        if rate["match_status"] == "excluded":
            continue
        if rate.get("scope_level") != "heading":
            continue
        if rate["score"] < 0.14:
            continue
        if top_heading_score is not None and rate["score"] < (top_heading_score - 0.13):
            continue

        append_rate_outcome(outcomes, added_rate_ids, primary, rate)
        family_key = rate_entry_family_key(rate.get("rate_entry_id"))
        if family_key:
            families_to_expand.add(family_key)

        if len(outcomes) >= max_options:
            break

    if families_to_expand:
        for rate in rates:
            family_key = rate_entry_family_key(rate.get("rate_entry_id"))
            if not family_key or family_key not in families_to_expand:
                continue
            if rate["match_status"] == "excluded":
                continue
            if rate.get("scope_level") != "heading":
                continue
            append_rate_outcome(outcomes, added_rate_ids, primary, rate)

    return outcomes


def append_rate_outcome(
    outcomes: list[dict[str, Any]],
    added_rate_ids: set[str],
    primary: dict[str, Any],
    rate: dict[str, Any],
) -> None:
    rate_entry_id = rate["rate_entry_id"]
    if rate_entry_id in added_rate_ids:
        return

    outcomes.append(
        {
            "service_code": primary["node_code"],
            "service_name": primary["node_name"],
            "heading_code": primary["heading_code"],
            "rate_entry_id": rate_entry_id,
            "business_key": rate.get("business_key"),
            "serial_no": rate.get("serial_no"),
            "clause_code": rate.get("clause_code"),
            "igst_rate": rate.get("igst_rate"),
            "cgst_rate": rate.get("cgst_rate"),
            "sgst_utgst_rate": rate.get("sgst_utgst_rate"),
            "match_status": rate.get("match_status"),
            "missing_facts": rate.get("missing_facts", []),
            "compliance_summary": rate.get("compliance_summary"),
            "service_description": rate.get("service_description"),
            "condition_text": rate.get("condition_text"),
            "score": rate.get("score"),
        }
    )
    added_rate_ids.add(rate_entry_id)


def rate_entry_family_key(rate_entry_id: str | None) -> str | None:
    if not rate_entry_id:
        return None
    match = re.fullmatch(r"(.*?\d+)[a-z]", rate_entry_id)
    if not match:
        return None
    return match.group(1)


def lexical_overlap_score(query_text: str, candidate_text: str, *, max_terms: int, per_term: float) -> float:
    query_terms = meaningful_terms(query_text)
    candidate_terms = meaningful_terms(candidate_text)
    overlap = len(query_terms & candidate_terms)
    return min(overlap, max_terms) * per_term


def meaningful_terms(text: str) -> set[str]:
    tokens = {
        token
        for token in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(token) > 2 and token not in STOP_WORDS
    }
    return tokens


STOP_WORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "our",
    "your",
    "their",
    "like",
    "other",
    "than",
    "any",
    "all",
    "are",
    "you",
    "has",
    "have",
    "had",
    "was",
    "were",
    "not",
    "into",
    "onto",
    "through",
    "where",
    "when",
    "who",
    "whom",
    "what",
    "which",
    "whose",
    "both",
    "either",
    "neither",
    "above",
    "below",
    "under",
    "over",
    "such",
    "same",
    "relating",
    "number",
    "serial",
    "more",
    "most",
    "less",
    "each",
    "every",
    "some",
    "provided",
    "provide",
    "provides",
    "providing",
    "service",
    "services",
    "supply",
    "supplied",
    "supplying",
    "food",
    "goods",
    "article",
    "human",
    "consumption",
    "drink",
}


def pick_recommended_result(primary: dict[str, Any], rates: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rates:
        return None

    top = next((rate for rate in rates if rate["match_status"] != "excluded"), None)
    if not top:
        return None

    return {
        "service_code": primary["node_code"],
        "service_name": primary["node_name"],
        "heading_code": primary["heading_code"],
        "heading_name": primary["heading_name"],
        "rate_entry_id": top["rate_entry_id"],
        "business_key": top["business_key"],
        "serial_no": top["serial_no"],
        "clause_code": top["clause_code"],
        "igst_rate": top["igst_rate"],
        "cgst_rate": top["cgst_rate"],
        "sgst_utgst_rate": top["sgst_utgst_rate"],
        "match_status": top["match_status"],
        "missing_facts": top["missing_facts"],
        "compliance_summary": top["compliance_summary"],
        "service_description": top["service_description"],
        "condition_text": top["condition_text"],
    }
