# FraudLens AI — Member 2 (5-Minute Presentation Guide)

This guide is written so you can clearly explain Member 2's threat-intelligence modules in a 5-minute live demo.

---

## 1. What Problem Does Member 2 Solve? (30 seconds)

When someone receives an email or payment request (for example, *"Please pay invoice INV-104 to this updated account"*), looking only at the message text is not enough. An attacker might:
- **Pretend to be a trusted company** using a lookalike domain (`examp1e.invalid` instead of `example.invalid`),
- **Send a sneaky link** hiding an IP address or redirect inside the URL, or
- **Take over a real employee's account** and set up a secret mailbox forwarding rule before sending a genuine-looking email.

Member 2 builds **three independent safety-check modules** that inspect the **sender**, the **technical details (URLs & email headers)**, and the **account behaviour (mailbox rules & logins)**.

---

## 2. How the Three Modules Work (2 minutes)

### Module 1: `sender_intelligence` (Who is sending this?)
- **Domain Normalization**: Converts domains to lowercase, removes trailing dots, and converts international characters (Punycode/IDNA) so attackers cannot hide behind formatting tricks.
- **Exact / Subdomain Matching**: Checks if the sender's domain matches the company's official domain list. It uses strict dot-boundary matching—so `notexample.invalid` will **never** match `example.invalid`.
- **Lookalike & Display Name Checks**: Flags if the display name mentions one domain while the actual email comes from another, or if the domain looks like a typo (`examp1e.invalid` vs `example.invalid`).
- **Important rule**: Even if the sender domain matches (`PASS`), that does **not** prove the email is safe—a real account could be compromised!

### Module 2: `technical_intelligence` (Are the links and email headers trustworthy?)
- **Safe Local URL Inspection**: Breaks URLs into parts (`scheme`, `host`, `port`, `query`) **without ever opening or fetching the link**. It flags IP-literal hosts (`198.51.100.42`), embedded `username@host` tricks, Punycode (`xn--`), and redirect parameters.
- **Email Header Parsing (`SPF`, `DKIM`, `DMARC`)**: Reads raw email headers if provided.
  - If headers are missing -> reports `UNKNOWN` (never guesses `PASS`!).
  - If headers say `pass` without a trusted mail-server signature -> still reports `UNKNOWN`, because anyone can type fake headers.

### Module 3: `behavioural_intelligence` (Did the sender's account act strangely recently?)
- **48-Hour Correlation Window**: Looks at mailbox and login logs up to 48 hours *before* the message was sent (ignoring future events and old events). Matches strictly by `sender_id == actor_id`, never by display name.
- **Mailbox Rules**: Flags if a user created/modified a rule that **forwards emails externally** AND **deletes them, hides the rule, or filters for words like `invoice` / `payment`**.
- **Session Logins**: Flags if the sender logged in from an **unfamiliar device** (`device_known = "no"`) shortly before a financial request.
- **Conservative Design**: If an unfamiliar IP address appears without a baseline, it reports `UNKNOWN` rather than falsely accusing the user.

---

## 3. How Member 2 Talks to the Rest of FraudLens AI (1 minute)

Member 2 does **not** decide the final risk label (`LOW_RISK`, `REVIEW_REQUIRED`, `HIGH_RISK`). Instead:
1. Member 3's backend passes a `Submission` and `AnalysisContext` into each of our three `analyze(submission, context)` functions.
2. Each module returns a standardized **Contract v1.1 `ModuleResult`** containing:
   - `status` (`completed` or `partial`)
   - `findings` (each with a fixed code like `SUSPICIOUS_FORWARDING_RULE`, severity `HIGH`/`MEDIUM`/`INFO`, and status `PASS`/`FAIL`/`UNKNOWN`/`NOT_APPLICABLE`)
   - `evidence` (with timestamps and source references)
   - `missing_information` (explaining what data was absent)
3. Member 3's Policy Engine combines Member 1's and Member 2's outputs to make the final decision (for example, triggering `POL-005` when our behavioural module flags a suspicious forwarding rule or unfamiliar device login on a payment request).

---

## 4. Live Demo Walkthrough (1.5 minutes)

Run this command in the terminal:
```bash
python3 -m threat_intelligence.demo_runner
```
Point out:
1. **`sender_domain_mismatch`**: Shows `ORG_DOMAIN_MISMATCH` (`HIGH`), `DISPLAY_NAME_DOMAIN_MISMATCH` (`MEDIUM`), and `LOOKALIKE_DOMAIN` (`MEDIUM`) catching `examp1e.invalid`, plus `SPF=UNKNOWN` because untrusted `pass` claims cannot be trusted.
2. **`suspicious_url_features`**: Shows local URL parsing catching an IP-literal host, `user@host`, port `8443`, redirect parameter, and Punycode without touching the internet.
3. **`04_mailbox_session` (Shared Fixture 04)**: Shows a genuine-looking domain (`example.invalid` -> `PASS`), missing headers (`UNKNOWN`), AND two `HIGH` behavioural failures (`SUSPICIOUS_FORWARDING_RULE` + `ANOMALOUS_SESSION`)—proving why domain alignment alone never means safe!
4. **`05_benign` (Shared Fixture 05)**: Shows a normal meeting email with missing optional headers producing zero `FAIL` findings and honest `UNKNOWN` header statuses.
