import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("bs4")

_spec = importlib.util.spec_from_file_location(
    "download_sec_filings", Path(__file__).parents[1] / "scripts" / "download_sec_filings.py"
)
download_sec_filings = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(download_sec_filings)


def test_html_to_text_strips_hidden_xbrl_and_keeps_table_rows():
    html = """
    <html><body>
      <div style="display:none"><ix:header>hidden xbrl facts</ix:header></div>
      <script>var x = 1;</script>
      <p>Item&nbsp;1A.   Risk Factors</p>
      <p>Liquidity risk is the risk that we cannot meet our obligations.</p>
      <table><tr><td>Net revenue</td><td>$ 100</td></tr><tr><td>Net income</td><td>$ 20</td></tr></table>
    </body></html>
    """
    text = download_sec_filings.html_to_text(html)
    assert "hidden xbrl" not in text
    assert "var x" not in text
    assert "Item 1A. Risk Factors" in text
    assert "Liquidity risk is the risk" in text
    lines = text.splitlines()
    assert lines.index("Net revenue") < lines.index("Net income")
