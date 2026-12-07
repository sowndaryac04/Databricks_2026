"""Bronze layer: incrementally ingest raw filing text files with Auto Loader.

Each .txt file in the Unity Catalog volume becomes one row. Auto Loader keeps
track of files it has already processed, so re-running the pipeline only picks
up newly uploaded filings.
"""

from pyspark import pipelines as dp
from pyspark.sql import functions as F

# Set in resources/sec_rag.pipeline.yml -> configuration.source_path
SOURCE_PATH = spark.conf.get("source_path")  # noqa: F821  (spark is provided by the pipeline runtime)


@dp.table(
    name="bronze_filings",
    comment="Raw SEC filing text, one row per file, ingested incrementally with Auto Loader.",
)
def bronze_filings():
    return (
        spark.readStream.format("cloudFiles")  # noqa: F821
        .option("cloudFiles.format", "text")
        .option("wholetext", "true")  # whole file as a single row instead of one row per line
        .option("pathGlobFilter", "*.txt")
        .load(SOURCE_PATH)
        .select(
            F.col("value").alias("raw_text"),
            F.col("_metadata.file_path").alias("source_file"),
            F.col("_metadata.file_modification_time").alias("file_modified_at"),
            F.current_timestamp().alias("ingested_at"),
        )
    )
