# API rate limits

Requests to the REST API are limited per workspace, not per key. The default allowance is
1,000 requests per minute, measured with a sliding window.

## Response headers

Every response carries `X-RateLimit-Limit`, `X-RateLimit-Remaining` and `X-RateLimit-Reset`.
When the allowance is exhausted the API returns HTTP 429 with a `Retry-After` header in
seconds. Clients should honour `Retry-After` rather than retrying immediately.

## Raising the limit

The limit can be raised on the Scale and Enterprise plans. Bulk reads should use the batch
export endpoint instead of a higher limit, because an export of any size counts as one
request against the allowance.
