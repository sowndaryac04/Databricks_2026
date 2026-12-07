# Databricks notebook source
# MAGIC %md
# MAGIC # 3. Evaluate retrieval quality
# MAGIC
# MAGIC A RAG system is only as good as its retrieval. This notebook asks company-specific
# MAGIC questions **without** a ticker filter and checks whether the index returns chunks
# MAGIC from the right company:
# MAGIC
# MAGIC * **Hit rate @k**: share of questions where the expected company appears in the top-k chunks
# MAGIC * **MRR** (mean reciprocal rank): rewards putting the right company first
# MAGIC
# MAGIC Results are saved to the `retrieval_eval_results` table so runs can be compared over
# MAGIC time (for example after changing chunk size or the embedding model).

# COMMAND ----------

# MAGIC %pip install -q databricks-vectorsearch

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace", "Catalog")
dbutils.widgets.text("schema", "sec_rag", "Schema")
dbutils.widgets.text("endpoint_name", "sec-rag-endpoint", "Vector search endpoint")
dbutils.widgets.text("k", "5", "Top-k")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
endpoint_name = dbutils.widgets.get("endpoint_name")
k = int(dbutils.widgets.get("k"))
index_name = f"{catalog}.{schema}.gold_filing_chunks_index"

# COMMAND ----------

# Company-specific questions for the default tickers in scripts/download_sec_filings.py.
# Edit this list if you index different companies.
EVAL_SET = [
    ("What does JPMorgan Chase say about its Consumer & Community Banking segment?", "JPM"),
    ("How does JPMorgan Chase describe its Corporate & Investment Bank?", "JPM"),
    ("What does Bank of America report about its Global Wealth & Investment Management business?", "BAC"),
    ("How does Bank of America describe Merrill and its wealth management advisors?", "BAC"),
    ("What does Citigroup say about its Services business and Treasury and Trade Solutions?", "C"),
    ("How does Citigroup describe its organizational simplification and transformation?", "C"),
    ("What does Wells Fargo say about the asset cap and its consent orders?", "WFC"),
    ("How does Wells Fargo describe its Consumer Banking and Lending segment?", "WFC"),
    ("What does Goldman Sachs report about its Global Banking & Markets segment?", "GS"),
    ("How does Goldman Sachs describe its Asset & Wealth Management segment?", "GS"),
    ("What does Morgan Stanley say about its Wealth Management segment?", "MS"),
    ("How does Morgan Stanley describe its Institutional Securities business?", "MS"),
]

# COMMAND ----------

from datetime import datetime, timezone

try:
    from databricks.ai_search.client import AISearchClient as SearchClient
except ImportError:
    from databricks.vector_search.client import VectorSearchClient as SearchClient

index = SearchClient(disable_notice=True).get_index(endpoint_name=endpoint_name, index_name=index_name)
indexed_tickers = {
    r["ticker"] for r in spark.table(f"{catalog}.{schema}.gold_filing_chunks").select("ticker").distinct().collect()
}

rows = []
for question, expected in EVAL_SET:
    if expected not in indexed_tickers:
        print(f"skip (no {expected} filings indexed): {question}")
        continue
    res = index.similarity_search(query_text=question, columns=["chunk_id", "ticker"], num_results=k)
    names = [c["name"] for c in res["manifest"]["columns"]]
    tickers = [dict(zip(names, r))["ticker"] for r in res.get("result", {}).get("data_array", [])]
    rank = tickers.index(expected) + 1 if expected in tickers else None
    rows.append(
        {
            "question": question,
            "expected_ticker": expected,
            "retrieved_tickers": ",".join(tickers),
            "hit": rank is not None,
            "reciprocal_rank": 1.0 / rank if rank else 0.0,
        }
    )

if not rows:
    raise ValueError("None of the evaluation tickers are indexed - edit EVAL_SET to match your filings.")

hit_rate = sum(r["hit"] for r in rows) / len(rows)
mrr = sum(r["reciprocal_rank"] for r in rows) / len(rows)
print(f"\nQuestions evaluated: {len(rows)}\nHit rate @{k}: {hit_rate:.0%}\nMRR: {mrr:.2f}")

# COMMAND ----------

run_at = datetime.now(timezone.utc)
results_df = spark.createDataFrame([{**r, "k": k, "run_at": run_at} for r in rows])
results_df.write.mode("append").saveAsTable(f"{catalog}.{schema}.retrieval_eval_results")
display(results_df)

# COMMAND ----------

import json

dbutils.notebook.exit(json.dumps({"questions": len(rows), f"hit_rate_at_{k}": round(hit_rate, 3), "mrr": round(mrr, 3)}))
