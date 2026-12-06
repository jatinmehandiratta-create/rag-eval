# API key authentication

Northwind accepts API keys on the `Authorization` header as `Bearer nw_live_...`. Keys are
issued per workspace from the console under Settings - Access. A workspace may hold up to
twenty active keys.

## Rotation

Keys do not expire on their own. Rotating a key creates the replacement first and leaves the
old key valid for a 24 hour overlap window, so a deploy can roll forward without a gap. The
old key stops working when the window closes or when you revoke it explicitly, whichever is
sooner.

## Scopes

A key carries one of three scopes: `read`, `write`, or `admin`. Scope is fixed at creation
and cannot be widened afterwards; to change scope, issue a new key. Keys with `admin` scope
cannot be created from the API, only from the console.
