"""Validate the evaluation dataset against the actual sample PDFs (run through the real extraction + cleaning pipeline).

Catches ground-truth mistakes before they silently skew results: unknown documents, pages out of range, evidence phrases
that are not on the stated pages, and expected numbers that are not on the stated pages (for lookup questions).
"""

from pathlib import Path

from app.rag.cleaning import clean_pages
from app.rag.extraction import extract_pdf
from app.agents.verification import extract_numbers
from evaluation.metrics import EvalItem, load_dataset, normalize, value_present
from evaluation.sample_corpus import REPORTS, build_pdf

# categories whose expected numbers are *stated* in the document (others are computed or counted)
_LOOKUP_CATEGORIES = {"factual", "table_column", "comparison"}


def corpus_pages() -> dict[str, list[str]]:
    """logical filename -> cleaned text per page (index 0 = page 1)."""
    return {r.filename: [p.text for p in clean_pages(extract_pdf(build_pdf(r)).pages)] for r in REPORTS}


def check_item(item: EvalItem, pages: dict[str, list[str]]) -> list[str]:
    problems: list[str] = []
    for source in item.sources:
        if source.document not in pages:
            problems.append(f"{item.id}: unknown document {source.document!r}")
            continue
        for page in source.pages:
            if not 1 <= page <= len(pages[source.document]):
                problems.append(f"{item.id}: {source.document} has no page {page}")
    if problems:
        return problems
    expected_text = [(s.document, p, normalize(pages[s.document][p - 1])) for s in item.sources for p in s.pages]
    for phrase in item.evidence_phrases:
        if not any(normalize(phrase) in text for _, _, text in expected_text):
            problems.append(f"{item.id}: evidence phrase {phrase!r} is not on any expected page")
    if item.category in _LOOKUP_CATEGORIES and item.expected_behavior == "answer":
        found = [n for _, _, text in expected_text for n in extract_numbers(text)]
        for value in item.expected_values:
            if not value_present(value, found, tolerance=0.0):
                problems.append(f"{item.id}: expected value {value:g} is not stated on any expected page")
    if item.expected_behavior != "answer" and (item.sources or item.expected_values):
        problems.append(f"{item.id}: a {item.expected_behavior!r} item must not list sources or values")
    return problems


def check_dataset(path: Path) -> list[str]:
    pages = corpus_pages()
    return [problem for item in load_dataset(path) for problem in check_item(item, pages)]
