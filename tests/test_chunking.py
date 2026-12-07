from itertools import pairwise

import pytest

from sec_rag.chunking import chunk_text, clean_text


def test_clean_text_drops_page_numbers_and_toc_lines():
    raw = "Item 1. Business\n\n12\n\nTable of Contents\nWe are a bank.\r\n\n\n\nItem 1A."
    assert clean_text(raw) == "Item 1. Business\n\nWe are a bank.\n\nItem 1A."


def test_clean_text_handles_empty_input():
    assert clean_text(None) == ""
    assert clean_text("   ") == ""


def test_short_text_is_a_single_chunk():
    assert chunk_text("A short paragraph.") == ["A short paragraph."]


def test_empty_text_gives_no_chunks():
    assert chunk_text("") == []
    assert chunk_text(None) == []


@pytest.mark.parametrize("max_chars,overlap", [(300, 50), (1500, 200), (120, 0)])
def test_chunks_never_exceed_max_chars(max_chars, overlap):
    paragraphs = [(f"Sentence number {i} is here. ") * (i % 7 + 1) for i in range(200)]
    paragraphs.append("x" * 5000)  # a table-like run with no spaces
    chunks = chunk_text("\n\n".join(paragraphs), max_chars=max_chars, overlap=overlap)
    assert chunks
    assert all(len(c) <= max_chars for c in chunks)


def test_consecutive_chunks_overlap():
    text = "\n\n".join(f"Paragraph {i} talks about credit risk and liquidity." for i in range(100))
    chunks = chunk_text(text, max_chars=400, overlap=80)
    assert len(chunks) > 1
    for prev, nxt in pairwise(chunks):
        head = nxt.split("\n\n")[0]
        assert head and head in prev  # the next chunk starts with the tail of the previous one


def test_no_text_is_lost():
    words = [f"w{i}" for i in range(3000)]
    text = "\n\n".join(" ".join(words[i : i + 30]) + "." for i in range(0, 3000, 30))
    joined = " ".join(chunk_text(text, max_chars=500, overlap=100))
    assert all(w in joined for w in words)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        chunk_text("abc", max_chars=0)
    with pytest.raises(ValueError):
        chunk_text("abc", max_chars=100, overlap=100)
