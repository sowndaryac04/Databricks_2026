# Databricks notebook source
# MAGIC %md
# MAGIC # 2. Ask questions about the filings (RAG)
# MAGIC
# MAGIC 1. **Retrieve**: semantic search over the chunk index (optionally filtered to one ticker).
# MAGIC 2. **Augment**: put the top chunks into a prompt as numbered excerpts.
# MAGIC 3. **Generate**: a Foundation Model chat endpoint answers using only those excerpts and cites them.

# COMMAND ----------

# MAGIC %pip install -q databricks-vectorsearch

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace", "Catalog")
dbutils.widgets.text("schema", "sec_rag", "Schema")
dbutils.widgets.text("endpoint_name", "sec-rag-endpoint", "Vector search endpoint")
dbutils.widgets.text("llm_endpoint", "databricks-meta-llama-3-3-70b-instruct", "LLM chat endpoint")
dbutils.widgets.text("question", "What are the main liquidity and funding risks this bank describes?", "Question")
dbutils.widgets.text("ticker", "JPM", "Ticker filter (blank = all)")
dbutils.widgets.text("num_results", "5", "Chunks to retrieve")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
endpoint_name = dbutils.widgets.get("endpoint_name")
llm_endpoint = dbutils.widgets.get("llm_endpoint")
question = dbutils.widgets.get("question")
ticker = dbutils.widgets.get("ticker").strip().upper()
num_results = int(dbutils.widgets.get("num_results"))
index_name = f"{catalog}.{schema}.gold_filing_chunks_index"

# COMMAND ----------

import json
import os
import sys

sys.path.insert(0, os.path.abspath(".."))  # make src/sec_rag importable from this notebook
from sec_rag.prompts import build_messages, source_label  # noqa: E402

try:
    from databricks.ai_search.client import AISearchClient as SearchClient
except ImportError:
    from databricks.vector_search.client import VectorSearchClient as SearchClient
from mlflow.deployments import get_deploy_client  # noqa: E402

index = SearchClient(disable_notice=True).get_index(endpoint_name=endpoint_name, index_name=index_name)
llm = get_deploy_client("databricks")

COLUMNS = ["chunk_id", "ticker", "form_type", "filing_date", "chunk_text"]


def retrieve(q: str, k: int = 5, ticker_filter: str = "") -> list[dict]:
    """Semantic search; returns chunks as dicts including the similarity score."""
    kwargs = {"query_text": q, "columns": COLUMNS, "num_results": k}
    if ticker_filter:
        kwargs["filters"] = {"ticker": ticker_filter}
    res = index.similarity_search(**kwargs)
    names = [c["name"] for c in res["manifest"]["columns"]]
    return [dict(zip(names, row)) for row in res.get("result", {}).get("data_array", [])]


def answer(q: str, k: int = 5, ticker_filter: str = "") -> tuple[str, list[dict]]:
    chunks = retrieve(q, k, ticker_filter)
    response = llm.predict(
        endpoint=llm_endpoint,
        inputs={"messages": build_messages(q, chunks), "max_tokens": 700, "temperature": 0.0},
    )
    return response["choices"][0]["message"]["content"], chunks

# COMMAND ----------

reply, sources = answer(question, num_results, ticker)

print(f"Q: {question}\n\n{reply}\n\nSources:")
for i, s in enumerate(sources, start=1):
    print(f"  [{i}] {source_label(s)}  (score {float(s.get('score', 0)):.3f})  chunk {s['chunk_id']}")

# COMMAND ----------

# MAGIC %md ## Try more questions
# MAGIC Change the widgets above, or run a few at once below.

# COMMAND ----------

more = [
    ("How does the company describe its exposure to interest rate risk?", ticker),
    ("What regulatory capital requirements does the company mention?", ticker),
    ("What does the filing say about cybersecurity risk?", ""),
]
for q, t in more:
    text, _ = answer(q, num_results, t)
    print(f"\n### {q}  [{t or 'all tickers'}]\n{text}")

# COMMAND ----------

# Return the main answer to the job run output
dbutils.notebook.exit(json.dumps({"question": question, "answer": reply, "sources": [source_label(s) for s in sources]}))
