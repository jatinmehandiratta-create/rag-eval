# Batch ingestion

Batch ingestion loads a file that already exists in object storage. Supported formats are
CSV, JSONL and Parquet. Submit a job with the source URI and a target table; the job runs
asynchronously and reports progress through the jobs API.

## Limits

A single batch job accepts a file up to 5 GB. Larger inputs should be split; jobs submitted
against the same target table are serialised, so splitting does not risk interleaved writes.

## Failure handling

A batch job is atomic per file: either every row lands or none do. Rows that fail validation
are written to a rejects file alongside the source, with a line number and a reason, and the
job finishes with status `completed_with_rejects`.
