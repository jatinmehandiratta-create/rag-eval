# Webhooks

Northwind delivers events by POSTing a JSON body to a URL you register. Delivery is at least
once, so handlers must be idempotent; the `event_id` field is stable across redeliveries.

## Retry policy

A delivery is considered failed if the endpoint does not return a 2xx within ten seconds.
Failed deliveries are retried with exponential backoff at 1, 5, 25 and 125 minutes - four
retries after the initial attempt, five attempts in total. After the final failure the event
is moved to the dead letter queue and the endpoint is marked unhealthy.

## Signature verification

Each request carries `X-Northwind-Signature`, an HMAC-SHA256 of the raw request body using
the endpoint's signing secret. Verify against the raw bytes, before any JSON parsing, or the
signature will not match.
