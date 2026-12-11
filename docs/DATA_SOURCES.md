# FraudLens AI v1.1 — Data Sources & Provenance

This document indexes the data sources and synthetic fixtures used across FraudLens AI without modifying Member 1 or Member 2's primary documentation.

1. **Message Classification Dataset & Frozen Model (Member 1)**
   - See [data/README.md](file:///Users/sesettysrisrujan/Documents/FraudLens/data/README.md) and [docs/M1_EVALUATION_REPORT.md](file:///Users/sesettysrisrujan/Documents/FraudLens/docs/M1_EVALUATION_REPORT.md) for dataset source, license, preprocessing, stratified split strategy, and measured evaluation metrics on `data/raw/spam.csv` and `data/processed/nb_spam_model_v1.json`.

2. **Organization Reference Data (Member 2)**
   - See [data/reference/README.md](file:///Users/sesettysrisrujan/Documents/FraudLens/data/reference/README.md) and [data/reference/organizations.json](file:///Users/sesettysrisrujan/Documents/FraudLens/data/reference/organizations.json) for synthetic reference records (`is_synthetic: true`, `source_type: "SYNTHETIC_DEMO"`).

3. **Canonical Shared Demo Fixtures (Member 3)**
   - `data/fixtures/01_otp.json` (`DEMO-01`)
   - `data/fixtures/02_new_beneficiary.json` (`DEMO-02`)
   - `data/fixtures/03_duplicate.json` (`DEMO-03`)
   - `data/fixtures/04_mailbox_session.json` (`DEMO-04`)
   - `data/fixtures/05_benign.json` (`DEMO-05`)
   - All five fixtures are strictly synthetic (`is_synthetic_demo: true`, `source_type: "SYNTHETIC_DEMO"`).
