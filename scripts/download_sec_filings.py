"""Download recent SEC filings from EDGAR and save them as clean text files.

Run this on your own computer (Databricks Free Edition restricts outbound
internet access), then upload the files to the Unity Catalog volume:

    pip install requests beautifulsoup4
    python scripts/download_sec_filings.py --user-agent "Your Name your.email@example.com"
    databricks fs cp -r sample_data/raw_filings dbfs:/Volumes/<catalog>/<schema>/raw_filings

The SEC asks every automated client to send a User-Agent with a name and email,
and to stay under 10 requests per second. See https://www.sec.gov/os/accessing-edgar-data

Files are named <TICKER>_<FORM>_<YYYY-MM-DD>.txt; the pipeline reads ticker,
form type and filing date from that name.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

DEFAULT_TICKERS = ["JPM", "BAC", "C", "WFC", "GS", "MS"]
TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"
REQUEST_PAUSE_S = 0.25  # stay well below the SEC's 10 requests/second limit


def html_to_text(html: str) -> str:
    """Convert an EDGAR (inline XBRL) HTML filing to readable plain text."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    # Hidden inline-XBRL header, scripts and styles are not part of the readable filing.
    for tag in soup.find_all(["script", "style", "ix:header"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.IGNORECASE)):
        tag.decompose()
    # Put each table row on its own line so financial tables stay readable.
    for row in soup.find_all("tr"):
        row.append("\n")
    text = soup.get_text(separator="\n")
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _get(session, url: str):
    response = session.get(url, timeout=60)
    response.raise_for_status()
    time.sleep(REQUEST_PAUSE_S)
    return response


def download(tickers: list[str], forms: list[str], per_ticker: int, out_dir: Path, user_agent: str) -> list[Path]:
    import requests

    session = requests.Session()
    session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
    out_dir.mkdir(parents=True, exist_ok=True)

    ticker_rows = _get(session, TICKER_MAP_URL).json().values()
    cik_by_ticker = {row["ticker"].upper(): int(row["cik_str"]) for row in ticker_rows}
    saved: list[Path] = []

    for ticker in (t.upper() for t in tickers):
        cik = cik_by_ticker.get(ticker)
        if cik is None:
            print(f"! {ticker}: not found in SEC ticker list, skipping")
            continue
        recent = _get(session, SUBMISSIONS_URL.format(cik=cik)).json()["filings"]["recent"]
        picked = 0
        for form, accession, filed, document in zip(
            recent["form"], recent["accessionNumber"], recent["filingDate"], recent["primaryDocument"], strict=True
        ):
            if form not in forms or not document:
                continue
            target = out_dir / f"{ticker}_{form}_{filed}.txt"
            if target.exists():
                print(f"= {target.name} already downloaded")
            else:
                url = ARCHIVE_URL.format(cik=cik, accession=accession.replace("-", ""), document=document)
                text = html_to_text(_get(session, url).text)
                target.write_text(text, encoding="utf-8")
                print(f"+ {target.name}  ({len(text):,} characters)")
            saved.append(target)
            picked += 1
            if picked >= per_ticker:
                break
        if picked == 0:
            print(f"! {ticker}: no {'/'.join(forms)} filings in the recent list")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--user-agent", required=True, help="Required by the SEC: your name and email")
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    parser.add_argument("--forms", nargs="+", default=["10-K"], help="Form types, e.g. 10-K 10-Q")
    parser.add_argument("--per-ticker", type=int, default=1, help="Most recent filings to keep per ticker")
    parser.add_argument("--out", type=Path, default=Path("sample_data/raw_filings"))
    args = parser.parse_args()

    if "@" not in args.user_agent:
        parser.error("--user-agent must include your email address, as the SEC requires")
    files = download(args.tickers, args.forms, args.per_ticker, args.out, args.user_agent)
    print(f"\nDone: {len(files)} file(s) in {args.out}")


if __name__ == "__main__":
    main()
