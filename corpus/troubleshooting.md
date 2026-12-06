# Troubleshooting common errors

## 401 invalid_key

The key was revoked, or it belongs to a different workspace than the resource. Check the
workspace id in the console. A key that has passed its rotation overlap window also returns
this error.

## 409 schema_conflict

The incoming rows do not match the target table's schema. Northwind does not widen column
types automatically. Alter the table first, then resubmit; the rejects file names the
offending column.

## 504 query_timeout

Queries are cancelled at 300 seconds. The usual cause is a missing partition filter, which
forces a full scan. Add a filter on the partition column, or materialise the result as a
table and query that instead.
