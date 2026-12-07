# Databricks notebook source
# MAGIC %md
# MAGIC # 1. Build the vector search index
# MAGIC
# MAGIC Creates (or refreshes) a **Delta Sync index** on `gold_filing_chunks`.
# MAGIC Databricks computes the embeddings with a Foundation Model embedding endpoint,
# MAGIC and because the source table has Change Data Feed enabled, each sync only
# MAGIC embeds chunks that are new or changed since the last run.
# MAGIC
# MAGIC Run the `sec_rag_etl` pipeline first so the source table exists.

# COMMAND ----------

# MAGIC %pip install -q databricks-vectorsearch

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace", "Catalog")
dbutils.widgets.text("schema", "sec_rag", "Schema")
dbutils.widgets.text("endpoint_name", "sec-rag-endpoint", "Vector search endpoint")
dbutils.widgets.text("embedding_model", "databricks-gte-large-en", "Embedding model endpoint")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
endpoint_name = dbutils.widgets.get("endpoint_name")
embedding_model = dbutils.widgets.get("embedding_model")

source_table = f"{catalog}.{schema}.gold_filing_chunks"
index_name = f"{catalog}.{schema}.gold_filing_chunks_index"
print(f"Source table: {source_table}\nIndex:        {index_name}\nEndpoint:     {endpoint_name}")

# COMMAND ----------

import time

# Databricks has renamed Vector Search to "AI Search"; support both client packages.
try:
    from databricks.ai_search.client import AISearchClient as SearchClient
except ImportError:
    from databricks.vector_search.client import VectorSearchClient as SearchClient

client = SearchClient(disable_notice=True)


def wait_for(check, what, timeout_s=1800, every_s=20):
    """Poll `check()` until it returns True, printing progress."""
    start = time.time()
    while not check():
        if time.time() - start > timeout_s:
            raise TimeoutError(f"Timed out waiting for {what}")
        print(f"  waiting for {what} ... {int(time.time() - start)}s")
        time.sleep(every_s)
    print(f"{what}: ready")

# COMMAND ----------

# MAGIC %md ## Endpoint (created once; Free Edition allows one endpoint)

# COMMAND ----------

existing = {e["name"] for e in client.list_endpoints().get("endpoints", [])}
if endpoint_name not in existing:
    print(f"Creating endpoint {endpoint_name} ...")
    client.create_endpoint(name=endpoint_name, endpoint_type="STANDARD")

wait_for(
    lambda: client.get_endpoint(endpoint_name).get("endpoint_status", {}).get("state") == "ONLINE",
    f"endpoint {endpoint_name}",
)

# COMMAND ----------

# MAGIC %md ## Index: create on first run, incremental sync afterwards

# COMMAND ----------

try:
    index = client.get_index(endpoint_name=endpoint_name, index_name=index_name)
    created_now = False
except Exception:  # index does not exist yet
    print(f"Creating Delta Sync index {index_name} ...")
    index = client.create_delta_sync_index(
        endpoint_name=endpoint_name,
        source_table_name=source_table,
        index_name=index_name,
        pipeline_type="TRIGGERED",
        primary_key="chunk_id",
        embedding_source_column="chunk_text",
        embedding_model_endpoint_name=embedding_model,
        columns_to_sync=["chunk_id", "ticker", "form_type", "filing_date", "chunk_index", "chunk_text"],
    )
    created_now = True

wait_for(lambda: index.describe().get("status", {}).get("ready", False), f"index {index_name}")

if not created_now:
    print("Index exists - triggering incremental sync of new/changed chunks")
    index.sync()
    time.sleep(30)
    wait_for(lambda: index.describe().get("status", {}).get("ready", False), "index sync")

status = index.describe().get("status", {})
print(f"Indexed rows: {status.get('indexed_row_count')}  |  state: {status.get('detailed_state')}")
