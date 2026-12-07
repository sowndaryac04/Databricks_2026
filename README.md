# SEC Filings Q&A Assistant: RAG on Databricks

An end-to-end **Retrieval-Augmented Generation (RAG)** data pipeline on Databricks that turns
long SEC 10-K filings from major US banks into a question-answering assistant with cited sources.

The project focuses on the **data engineering** behind a GenAI application: incremental ingestion,
a Medallion lakehouse, data-quality rules, document chunking, an incrementally synced vector index,
grounded LLM answers, retrieval evaluation, and deployment as code.

```mermaid
flowchart LR
    A[EDGAR 10-K filings<br/>download script] -->|.txt files| B[(Unity Catalog<br/>volume)]
    B -->|Auto Loader| C[bronze_filings]
    C -->|clean + parse metadata<br/>expectations| D[silver_filings]
    D -->|chunk with overlap| E[gold_filing_chunks<br/>Change Data Feed]
    E -->|Delta Sync +<br/>managed embeddings| F[(Vector Search<br/>index)]
    Q[User question] --> F
    F -->|top-k chunks| G[Prompt with<br/>numbered excerpts]
    G --> H[Foundation Model<br/>LLM] --> I[Answer with<br/>citations]
```

## What it does

| Layer | Implementation |
|---|---|
| **Ingestion** | `scripts/download_sec_filings.py` pulls the latest 10-K filings for JPM, BAC, C, WFC, GS and MS from SEC EDGAR, strips the inline-XBRL markup and saves clean text. **Auto Loader** ingests new files from a Unity Catalog volume incrementally. |
| **Bronze** | `bronze_filings`: one row per filing with source file metadata. |
| **Silver** | `silver_filings`: cleaned text plus ticker, form type and filing date. **Pipeline expectations** drop files with invalid names or empty text. |
| **Gold** | `gold_filing_chunks`: overlapping ~1,500-character chunks that follow paragraph and sentence boundaries, with **Change Data Feed** enabled for incremental index sync. `gold_filing_stats` is a materialized view for monitoring. |
| **Vector search** | A **Delta Sync index** with Databricks-managed embeddings (`databricks-gte-large-en`). Triggered syncs embed only new or changed chunks. |
| **Generation** | Retrieved chunks become numbered excerpts in the prompt. A Foundation Model chat endpoint answers **only from those excerpts** and cites them as `[1]`, `[2]`, …, or says it could not find the answer. |
| **Evaluation** | `03_evaluate_retrieval` measures **hit rate @k** and **MRR** on company-specific questions and appends each run to a Delta table so changes to chunking or embeddings can be compared. |
| **Deployment** | Everything (schema, volume, pipeline, job with a file-arrival trigger) is defined as code with **Declarative Automation Bundles**. Unit tests run in **GitHub Actions**. |

## Tech stack

Databricks · Lakeflow Spark Declarative Pipelines · Auto Loader · Unity Catalog (volumes, Delta tables) ·
Mosaic AI Vector Search · Foundation Model APIs (embeddings + LLM) · Lakeflow Jobs ·
Declarative Automation Bundles · PySpark · Python · pytest · GitHub Actions

## Repository layout

```
databricks.yml                     bundle definition and variables (catalog, schema, endpoints)
resources/
  storage.yml                      Unity Catalog schema + managed volume
  sec_rag.pipeline.yml             serverless Lakeflow pipeline
  sec_rag.job.yml                  job: pipeline -> index -> Q&A -> evaluation
src/
  sec_rag/                         pure-Python helpers (unit tested)
    chunking.py                    text cleaning + overlapping chunker
    filenames.py                   ticker / form / date from file names
    prompts.py                     grounded prompt with numbered citations
  sec_rag_etl/transformations/     bronze, silver and gold pipeline code
  notebooks/
    01_build_vector_index.py       create endpoint + Delta Sync index, incremental sync
    02_ask_questions.py            retrieve -> augment -> generate
    03_evaluate_retrieval.py       hit rate @k and MRR
scripts/download_sec_filings.py    EDGAR downloader (run locally)
tests/                             pytest unit tests
```

## How to run it

Works on **Databricks Free Edition** (serverless). Free Edition allows one vector search endpoint
and restricts outbound internet, so filings are downloaded on your own computer and then uploaded.

1. **Install tools locally:** the [Databricks CLI](https://docs.databricks.com/dev-tools/cli/install.html),
   then `pip install requests beautifulsoup4`.
2. **Configure:** set your workspace URL in `databricks.yml` (`targets.dev.workspace.host`) and run
   `databricks auth login --host <your-workspace-url>`.
3. **Deploy:**
   ```bash
   databricks bundle validate
   databricks bundle deploy
   ```
   This creates the schema `sec_rag` (prefixed in dev mode), the `raw_filings` volume, the pipeline and the job.
4. **Download filings** (the SEC requires a User-Agent with your name and email):
   ```bash
   python scripts/download_sec_filings.py --user-agent "Your Name you@example.com"
   ```
5. **Upload them** to the volume. Check the deployed schema name in Catalog Explorer
   (in dev mode it is prefixed, for example `dev_yourname_sec_rag`):
   ```bash
   databricks fs cp -r sample_data/raw_filings dbfs:/Volumes/workspace/<schema>/raw_filings
   ```
6. **Run the job:**
   ```bash
   databricks bundle run sec_rag_job
   ```
   Or open the notebooks in `src/notebooks` and ask your own questions with the widgets.

### Example questions
- *What are the main liquidity and funding risks this bank describes?* (filtered to one ticker)
- *How does the company describe its exposure to interest rate risk?*
- *What does Wells Fargo say about the asset cap and its consent orders?*

## Design choices

- **Chunking:** about 1,500 characters with 200 characters of overlap, split on paragraph and then
  sentence boundaries, so each chunk stays coherent and fits comfortably in the embedding model's context.
- **Metadata in the file name** (`JPM_10-K_2025-02-14.txt`) lets every chunk carry ticker and date,
  which powers filtered search and source citations.
- **Triggered sync + Change Data Feed:** the index only re-embeds changed chunks, which keeps cost low.
- **Grounded prompting:** the model must cite excerpts and admit when the answer is not in the filings,
  which reduces hallucinations, and it is told not to give investment advice.
- **Tested helpers:** chunking, metadata parsing and prompt building are plain Python, unit tested
  with pytest in CI, and shared by the pipeline and notebooks.

## Running the tests

```bash
pip install pytest beautifulsoup4
pytest
```

---
Built by **Sowndarya Chandrasekaran** · [LinkedIn](https://www.linkedin.com/in/sowndarya-chandrasekaran)
