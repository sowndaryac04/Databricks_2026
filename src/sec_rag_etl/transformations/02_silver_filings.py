"""Silver layer: clean the text and attach filing metadata, with data-quality rules.

Rows that fail an expectation are dropped and counted in the pipeline event log,
so bad files (wrong name, empty export) never reach the vector index.
"""

from pyspark import pipelines as dp
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

from sec_rag.chunking import clean_text
from sec_rag.filenames import parse_filing_name

_filing_info_schema = StructType(
    [
        StructField("ticker", StringType()),
        StructField("form_type", StringType()),
        StructField("filing_date", StringType()),
    ]
)
filing_info = F.udf(lambda path: tuple(parse_filing_name(path)), _filing_info_schema)
clean = F.udf(clean_text, StringType())


@dp.table(
    name="silver_filings",
    comment="Cleaned filing text with ticker, form type and filing date parsed from the file name.",
)
@dp.expect_or_drop("valid_file_name", "ticker IS NOT NULL AND filing_date IS NOT NULL")
@dp.expect_or_drop("has_meaningful_text", "char_count > 1000")
def silver_filings():
    return (
        spark.readStream.table("bronze_filings")  # noqa: F821
        .withColumn("info", filing_info("source_file"))
        .withColumn("clean_text", clean("raw_text"))
        .select(
            F.sha2("source_file", 256).alias("filing_id"),
            F.col("info.ticker").alias("ticker"),
            F.col("info.form_type").alias("form_type"),
            F.to_date("info.filing_date").alias("filing_date"),
            "clean_text",
            F.length("clean_text").alias("char_count"),
            "source_file",
            "ingested_at",
        )
    )
