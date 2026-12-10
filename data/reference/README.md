# Synthetic Organization Reference Data

All records in `organizations.json` are **100% synthetic** demonstration fixtures created for FraudLens AI v1.1 (Member 2).

- **Domain suffix**: Uses `.invalid` (RFC 2606 reserved top-level domain) to guarantee no accidental collision with real-world organizations or live DNS lookups.
- **Schema**: Matches `OrganizationReference` in Shared Contract v1.1 Section D (`organization_name`, `authoritative_domains`, `source_type`, `source_reference`, `is_synthetic`).
- **Provenance**: `source_type = "SYNTHETIC_DEMO"`, `is_synthetic = true`.
- **Limitation**: Synthetic references are authoritative only within the local demo/test environment.
