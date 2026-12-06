# Streaming ingestion

Streaming ingestion accepts events over a persistent connection and makes them queryable
within a few seconds. Use it for telemetry and clickstream data, not for backfills.

## Limits

A stream accepts up to 10,000 events per second per workspace and a maximum event size of
1 MB. Exceeding the event rate applies backpressure rather than dropping events; the client
library surfaces this as a slow write rather than an error.

## Ordering and duplicates

Ordering is preserved per partition key and not across keys. Delivery is at least once, so
consumers should deduplicate on the producer supplied `event_key`. There is no atomicity
guarantee across a batch of streamed events, unlike batch ingestion.
