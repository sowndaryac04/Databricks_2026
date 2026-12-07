"""Parse filing metadata from file names.

The download script saves each filing as  <TICKER>_<FORM>_<YYYY-MM-DD>.txt,
for example  JPM_10-K_2025-02-14.txt . Keeping metadata in the file name lets
the pipeline attach ticker, form type and filing date to every chunk, which
the RAG notebook uses for filtering and for citing sources.
"""

from __future__ import annotations

import re
from typing import NamedTuple

_PATTERN = re.compile(
    r"(?P<ticker>[A-Z0-9.\-]+)_(?P<form>10-K|10-Q|8-K|20-F|40-F)_(?P<date>\d{4}-\d{2}-\d{2})\.txt$",
    re.IGNORECASE,
)


class FilingInfo(NamedTuple):
    ticker: str | None
    form_type: str | None
    filing_date: str | None  # ISO date string; cast to DATE in Spark


def parse_filing_name(path: str | None) -> FilingInfo:
    """Return (ticker, form_type, filing_date) from a path or file name.

    Unrecognised names return all None, so the pipeline's data-quality
    expectations can flag them instead of the job failing.
    """
    if not path:
        return FilingInfo(None, None, None)
    name = path.rstrip("/").split("/")[-1]
    match = _PATTERN.search(name)
    if not match:
        return FilingInfo(None, None, None)
    return FilingInfo(
        match.group("ticker").upper(),
        match.group("form").upper(),
        match.group("date"),
    )
