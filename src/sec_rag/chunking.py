"""Text cleaning and chunking for long financial filings.

RAG quality depends heavily on how documents are split. 10-K filings are long
(often 300k+ characters), so we split them into overlapping chunks that follow
paragraph boundaries where possible. Overlap keeps a sentence that straddles
two chunks retrievable from either side.
"""

from __future__ import annotations

import re

DEFAULT_MAX_CHARS = 1500
DEFAULT_OVERLAP = 200

# Lines that are noise in EDGAR text exports: bare page numbers and
# repeated "Table of Contents" back-links.
_NOISE_LINE = re.compile(r"^\s*(\d{1,3}|table of contents)\s*$", re.IGNORECASE)


def clean_text(text: str | None) -> str:
    """Normalise whitespace and drop page-number / table-of-contents lines.

    Paragraph breaks (blank lines) are preserved because the chunker uses them.
    """
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    lines = [ln.strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if not _NOISE_LINE.match(ln)]
    text = "\n".join(lines)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)  # collapse runs of blank lines
    return text.strip()


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """Split a paragraph longer than max_chars on sentence ends, then hard-cut."""
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        while len(sentence) > max_chars:  # a single run-on "sentence" (e.g. a table)
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if current and len(current) + 1 + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def chunk_text(
    text: str | None,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP,
) -> list[str]:
    """Split text into chunks of at most max_chars characters.

    Chunks are built from whole paragraphs where possible. Each chunk after the
    first starts with the last `overlap` characters of the previous chunk
    (trimmed to a word boundary) so context is not lost at the seams.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap < max_chars:
        raise ValueError("overlap must be >= 0 and smaller than max_chars")

    text = clean_text(text)
    if not text:
        return []

    # A unit must still fit after the overlap tail and the "\n\n" separator.
    unit_limit = max(1, max_chars - overlap - 2)
    units: list[str] = []
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        units.extend(_split_long(para, unit_limit) if len(para) > unit_limit else [para])

    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}" if current else unit
        if len(candidate) <= max_chars:
            current = candidate
            continue
        chunks.append(current)
        tail = current[-overlap:] if overlap else ""
        if tail and " " in tail:
            tail = tail[tail.index(" ") + 1 :]  # start the overlap on a word boundary
        current = f"{tail}\n\n{unit}" if tail else unit
    if current:
        chunks.append(current)
    return chunks
