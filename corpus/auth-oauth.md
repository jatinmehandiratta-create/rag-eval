# OAuth 2.0 authentication

Interactive applications should use OAuth rather than a static API key. Northwind implements
the authorization code flow with PKCE. The authorization endpoint is
`https://auth.northwind.example/authorize` and the token endpoint is
`https://auth.northwind.example/oauth/token`.

## Token lifetimes

An access token is valid for one hour. A refresh token is valid for thirty days and is
single use: each refresh returns a new refresh token and invalidates the one presented.
Reusing a consumed refresh token revokes the entire token family, which is the documented
response to a suspected replay.

## Redirect URIs

Redirect URIs must be registered in advance and matched exactly, including trailing slash.
Wildcards are not supported. `http://localhost` on any port is permitted for development.
