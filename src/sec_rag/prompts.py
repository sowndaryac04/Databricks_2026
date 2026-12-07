"""Prompt construction for grounded question answering.

The model is told to answer only from the retrieved passages and to cite them
by number, which keeps answers traceable back to a specific filing.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

SYSTEM_PROMPT = (
    "You are a financial research assistant. Answer the user's question using ONLY "
    "the numbered SEC filing excerpts provided. Cite every fact with the excerpt "
    "number in square brackets, for example [2]. If the excerpts do not contain the "
    "answer, reply exactly: \"I could not find this in the indexed filings.\" "
    "Do not use outside knowledge and do not give investment advice."
)


def source_label(chunk: Mapping) -> str:
    """Human-readable label such as 'JPM 10-K filed 2025-02-14'."""
    parts = [chunk.get("ticker"), chunk.get("form_type")]
    label = " ".join(p for p in parts if p) or "Unknown filing"
    if chunk.get("filing_date"):
        label += f" filed {chunk['filing_date']}"
    return label


def format_context(chunks: Iterable[Mapping]) -> str:
    """Number each retrieved chunk so the model can cite it."""
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        blocks.append(f"[{i}] ({source_label(chunk)})\n{chunk.get('chunk_text', '').strip()}")
    return "\n\n".join(blocks)


def build_messages(question: str, chunks: list[Mapping]) -> list[dict]:
    """Chat messages for an OpenAI-compatible chat endpoint."""
    if not question or not question.strip():
        raise ValueError("question must not be empty")
    context = format_context(chunks) if chunks else "(no excerpts were retrieved)"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Excerpts:\n{context}\n\nQuestion: {question.strip()}"},
    ]
