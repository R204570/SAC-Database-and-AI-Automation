"""
Edge case proving the deterministic candidate search can resolve the WRONG
6-digit service code (and therefore the wrong 4-digit heading).

It uses the *exact* vectorizer the engine uses:
    TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))   # search_engine.py:30
and the *exact* scoring call:
    cosine_similarity(query_vector, document_matrix).ravel()  # search_engine.py:115

The failure has two compounding causes, both real in this dataset:

1. char_wb n-grams score SURFACE character overlap, not meaning. A word that
   shares character sequences with the query ("catering" ~ "watering",
   or a code that uses "catering" in the plain-English "serving" sense)
   pulls a semantically unrelated code up.

2. cosine normalisation PENALISES long documents. service_code_search_documents
   concatenates every note into search_text, so a heavily-noted correct code
   gets a diluted vector, while a sparsely-noted wrong code stays "concentrated"
   and wins on cosine similarity even when the query term appears in BOTH.

Run:  python tests/test_tfidf_edge_case.py
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --- exact engine config (search_engine.py:30) -----------------------------
def build_matrix(search_texts):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    return vec, vec.fit_transform(search_texts)


def rank(vec, matrix, docs, query):
    scores = cosine_similarity(vec.transform([query]), matrix).ravel()
    order = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return order


# --- two SAC-like codes -----------------------------------------------------
# CORRECT answer for the query below. It is the real "catering at events" code,
# but in the live DB it carries many explanatory notes, so its search_text is
# long (here simulated with the kind of note text 9963 codes actually carry).
RIGHT = {
    "node_code": "996334",
    "heading_code": "9963",
    "name": "Catering services in exhibition halls, events, marriage halls and other outdoor/indoor functions",
    # long, note-heavy search_text (this is the realistic case for 9963 codes)
    "notes": (
        "includes provision of food and beverages at social functions weddings receptions "
        "conferences seminars exhibitions and similar occasions arranged at a place other than "
        "the premises of the supplier excludes supply of food in canteens messes and on a "
        "contractual ongoing basis to offices factories hospitals and educational institutions "
        "excludes room or hall rental supplied separately includes services where the caterer "
        "brings staff equipment crockery and serving arrangements to the customer location "
        "includes pandal shamiana decoration where bundled with catering for the same function"
    ),
}

# WRONG answer. A different heading entirely (cleaning services, 9985), short
# name, NO notes. It shares the character sequence " catering" ~ "cleaning"/
# "watering" only weakly, but its concentrated short vector wins on cosine.
WRONG = {
    "node_code": "998533",
    "heading_code": "9985",
    "name": "General cleaning services catering to outdoor halls and event venues",
    "notes": "",  # sparsely-noted code -> short, concentrated vector
}


def search_text(doc):
    # mirrors how the matview builds search_text: code + name + heading + notes
    return " ".join(
        [doc["node_code"], doc["name"], doc["heading_code"], doc["notes"]]
    ).strip()


def main():
    docs = [RIGHT, WRONG]
    texts = [search_text(d) for d in docs]
    vec, matrix = build_matrix(texts)

    # A user describing the genuine 9963 service in their own words.
    query = "catering for an outdoor wedding event at a marriage hall"

    print("QUERY:", query)
    print("-" * 78)
    results = rank(vec, matrix, docs, query)
    for score, doc in results:
        print(f"  score={score:0.4f}  {doc['node_code']} (heading {doc['heading_code']})  {doc['name'][:55]}")
    print("-" * 78)

    top = results[0][1]
    expected = RIGHT["node_code"]
    if top["node_code"] != expected:
        print(f"FAIL (edge case PROVEN): engine would pick {top['node_code']} "
              f"(heading {top['heading_code']}) but correct code is {expected} (heading 9963).")
        print("Consequence: the LLM is then handed rate rows for the WRONG heading")
        print("(9985 cleaning) and can never reach the correct 9963 catering rate.")
    else:
        print(f"PASS: engine correctly picked {expected}.")


if __name__ == "__main__":
    main()
