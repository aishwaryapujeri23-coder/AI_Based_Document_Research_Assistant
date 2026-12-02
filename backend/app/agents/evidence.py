"""Turn raw MCP tool output into Evidence, and decide whether there is enough of it to answer."""

from typing import Any

from app.agents.schemas import AssessmentReport, Evidence

MAX_METADATA_SECTIONS = 40


def _pages(first: int | None, last: int | None) -> str:
    return "" if first is None else (f"page {first}" if first == last else f"pages {first}-{last}")


def evidence_from_tool(tool: str, arguments: dict[str, Any], data: dict[str, Any]) -> list[Evidence]:
    """Normalise one successful tool result. Unknown tools yield no evidence (never trust blindly)."""
    if tool == "search_documents":
        return [
            Evidence("passage", r["document_name"], r["text"], r["document_id"], r["page_number"], r.get("section_title"),
                     r.get("score"), r.get("chunk_id"), tool)
            for r in data.get("results", [])
        ]

    if tool == "get_document_metadata":
        if "documents" in data:  # listing
            return [
                Evidence("metadata", d["filename"], f"{d['filename']}: {d['page_count']} pages, title={d.get('title')!r}, author={d.get('author')!r}.",
                         d["document_id"], None, None, None, None, tool)
                for d in data["documents"]
            ]
        sections = data.get("sections", [])[:MAX_METADATA_SECTIONS]
        lines = [f"{data['filename']}: {data['page_count']} pages, title={data.get('title')!r}, author={data.get('author')!r}."]
        lines += [f"Section '{s['title']}' is on {_pages(s['first_page'], s['last_page'])}." for s in sections]
        return [Evidence("metadata", data["filename"], "\n".join(lines), data["document_id"], None, None, None, None, tool)]

    if tool == "query_document_database":
        name = data.get("query_name")
        if name == "search_text":
            return [
                Evidence("passage", m["document"], m["snippet"], m.get("document_id"), m["page_number"], m.get("section_title"),
                         None, None, f"{tool}:{name}")
                for m in data.get("matches", [])
            ]
        if name == "find_sections":
            return [
                Evidence("metadata", s["document"], f"Section '{s['section_title']}' is on {_pages(s['first_page'], s['last_page'])}.",
                         s.get("document_id"), s["first_page"], s["section_title"], None, None, f"{tool}:{name}")
                for s in data.get("sections", [])
            ]
        if name == "chunks_on_page":
            return [
                Evidence("passage", data.get("document") or "unknown document", c["text"], data.get("document_id"), data["page_number"],
                         c.get("section_title"), None, c.get("chunk_id"), f"{tool}:{name}")
                for c in data.get("chunks", [])
            ]
        if name == "list_documents":
            return [
                Evidence("metadata", d["filename"], f"{d['filename']}: {d['page_count']} pages.", d["document_id"], None, None, None, None, f"{tool}:{name}")
                for d in data.get("documents", [])
            ]
    return []


def _strength(e: Evidence) -> float:
    return 1.0 if e.score is None else e.score


def merge_evidence(items: list[Evidence]) -> list[Evidence]:
    """De-duplicate (same document/page/text) keeping the strongest, ordered best-first."""
    best: dict[tuple, Evidence] = {}
    for e in items:
        key = (e.document_name, e.page_number, e.kind, e.text[:200])
        if key not in best or _strength(e) > _strength(best[key]):
            best[key] = e
    return sorted(best.values(), key=_strength, reverse=True)


def assess_evidence(
    candidates: list[Evidence], *, min_score: float, max_items: int, retrieval_attempted: bool = True
) -> tuple[AssessmentReport, list[Evidence]]:
    """Keep evidence at/above the relevance threshold. Sufficient = at least one strong item."""
    strong = [e for e in candidates if _strength(e) >= min_score][:max_items]
    for i, e in enumerate(strong, start=1):
        e.index = i
    scores = [e.score for e in candidates if e.score is not None]
    best = max(scores) if scores else None
    dropped = len(candidates) - len(strong)
    if strong:
        return AssessmentReport(True, "ok", best, len(strong), dropped), strong
    if not candidates:
        return AssessmentReport(False, "no_results", None, 0, 0), []
    return AssessmentReport(False, "low_relevance", best, 0, dropped), []
