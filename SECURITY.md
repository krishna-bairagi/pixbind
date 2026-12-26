# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `0.1.x` | Yes |

## Security Properties

- `pixbind lint` is strictly **non-executing** (`ast.parse` only) and safe to run on untrusted Python repositories.
- `pixbind verify` loads `.npz` archives with `allow_pickle=False` and validates all array dtypes, ranks, shapes, and masks before verification.
- HTML reports escape all dynamic fields via `html.escape`.
- File outputs use atomic temporary files with `fsync` and owner-only `0o600` permissions on POSIX.

## Reporting a Vulnerability

Please report security issues via GitHub Security Advisories on `krishna-bairagi/pixbind` rather than opening a public issue.
