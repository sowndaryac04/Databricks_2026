import pytest

from sec_rag.filenames import parse_filing_name
from sec_rag.prompts import SYSTEM_PROMPT, build_messages, format_context, source_label


@pytest.mark.parametrize(
    "path,expected",
    [
        ("/Volumes/workspace/sec_rag/raw_filings/JPM_10-K_2025-02-14.txt", ("JPM", "10-K", "2025-02-14")),
        ("dbfs:/Volumes/x/y/z/brk.b_10-q_2024-11-04.txt", ("BRK.B", "10-Q", "2024-11-04")),
        ("GS_8-K_2025-01-15.txt", ("GS", "8-K", "2025-01-15")),
    ],
)
def test_parse_valid_names(path, expected):
    assert tuple(parse_filing_name(path)) == expected


@pytest.mark.parametrize("path", [None, "", "notes.txt", "JPM_10-K.txt", "JPM_10-K_2025-02-14.pdf"])
def test_parse_invalid_names_returns_nones(path):
    assert tuple(parse_filing_name(path)) == (None, None, None)


def test_source_label():
    chunk = {"ticker": "JPM", "form_type": "10-K", "filing_date": "2025-02-14"}
    assert source_label(chunk) == "JPM 10-K filed 2025-02-14"
    assert source_label({}) == "Unknown filing"


def test_context_is_numbered_for_citations():
    chunks = [
        {"ticker": "JPM", "form_type": "10-K", "filing_date": "2025-02-14", "chunk_text": "Net revenue rose."},
        {"ticker": "BAC", "form_type": "10-K", "filing_date": "2025-02-25", "chunk_text": "Credit costs fell."},
    ]
    context = format_context(chunks)
    assert context.startswith("[1] (JPM 10-K filed 2025-02-14)\nNet revenue rose.")
    assert "[2] (BAC 10-K filed 2025-02-25)\nCredit costs fell." in context


def test_build_messages():
    msgs = build_messages("  What drove revenue?  ", [{"ticker": "JPM", "chunk_text": "Rates."}])
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert msgs[1]["role"] == "user"
    assert msgs[1]["content"].endswith("Question: What drove revenue?")


def test_build_messages_without_context_and_empty_question():
    assert "(no excerpts were retrieved)" in build_messages("Q?", [])[1]["content"]
    with pytest.raises(ValueError):
        build_messages("   ", [])
