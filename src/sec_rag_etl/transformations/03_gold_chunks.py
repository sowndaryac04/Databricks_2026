"""Gold layer: split each filing into overlapping chunks ready for embedding.

gold_filing_chunks is the source table for the Delta Sync vector index, so it
has Change Data Feed enabled; the index then syncs incrementally, embedding
only new or changed chunks.
"""

from pyspark import pipelines as dp
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, StringType

from sec_rag.chunking import chunk_text

MAX_CHARS = int(spark.conf.get("chunk_max_chars", "1500"))  # noqa: F821
OVERLAP = int(spark.conf.get("chunk_overlap_chars", "200"))  # noqa: F821

split_into_chunks = F.udf(lambda text: chunk_text(text, MAX_CHARS, OVERLAP), ArrayType(StringType()))


@dp.table(
    name="gold_filing_chunks",
    comment="Overlapping text chunks with filing metadata; source table for the vector search index.",
    table_properties={"delta.enableChangeDataFeed": "true"},
)
@dp.expect("chunk_within_size_limit", f"length(chunk_text) <= {MAX_CHARS}")
@dp.expect_or_drop("chunk_not_empty", "length(trim(chunk_text)) > 0")
def gold_filing_chunks():
    return (
        spark.readStream.table("silver_filings")  # noqa: F821
        .select(
            "filing_id",
            "ticker",
            "form_type",
            "filing_date",
            "source_file",
            F.posexplode(split_into_chunks("clean_text")).alias("chunk_index", "chunk_text"),
        )
        .withColumn("chunk_id", F.concat_ws("-", F.substring("filing_id", 1, 16), F.col("chunk_index")))
    )


@dp.materialized_view(
    name="gold_filing_stats",
    comment="Monitoring view: chunk counts and sizes per filing.",
)
def gold_filing_stats():
    return (
        spark.read.table("gold_filing_chunks")  # noqa: F821
        .groupBy("ticker", "form_type", "filing_date")
        .agg(
            F.count("*").alias("chunk_count"),
            F.round(F.avg(F.length("chunk_text")), 0).alias("avg_chunk_chars"),
            F.max(F.length("chunk_text")).alias("max_chunk_chars"),
        )
    )
