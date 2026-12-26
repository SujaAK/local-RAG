"""S7. Evidence packing with consistent passage IDs and formatting."""
from __future__ import annotations

from .utils import approx_tokens


def render_evidence(evidence: list[dict]) -> str:
    """Render evidence using the same IDs and headers used by the packer."""
    parts = []
    for i, item in enumerate(evidence, 1):
        parts.append(
            f"[S{i}] ({item['title']}, {item['year']}, section: {item['section']})\n"
            f"{item['text']}"
        )
    return "\n\n".join(parts)


def pack_evidence(chunks: list[dict], budget_tokens: int):
    evidence = []
    for c in chunks:
        candidate = {
            "id": f"S{len(evidence) + 1}",
            "chunk_id": c["chunk_id"],
            "paper_id": c["paper_id"],
            "title": c["title"],
            "year": c["year"],
            "section": c["section"],
            "page": c["page"],
            "text": c["text"],
        }
        if approx_tokens(render_evidence(evidence + [candidate])) > budget_tokens:
            break
        evidence.append(candidate)
    return evidence, render_evidence(evidence)
