"""Unit tests for domain_analyzer.py and sender_analyzer.py."""

import unittest

from threat_intelligence import domain_analyzer, sender_analyzer


def _make_submission(
    *,
    email_address="accounts@example.invalid",
    display_name="Accounts Team",
    claimed_organization="Example Ltd",
    channel="email",
):
    return {
        "contract_version": "1.1",
        "submission_id": "TEST-SND-01",
        "submitted_at": "2026-12-10T15:00:00Z",
        "channel": channel,
        "content": {"subject": "Test", "body": "Hello", "urls": [], "raw_headers": None},
        "sender": {
            "sender_id": "SENDER-01",
            "display_name": display_name,
            "email_address": email_address,
            "phone_number": None,
            "claimed_organization": claimed_organization,
            "known_sender": "unknown",
        },
        "context": {},
        "attachments": [],
        "provenance": {"input_mode": "test_fixture", "is_synthetic_demo": True},
    }


def _make_context(org_refs):
    return {
        "mailbox_events": [],
        "session_events": [],
        "erp_master_data_events": [],
        "payment_history": [],
        "organization_reference_data": org_refs,
        "execution_mode": "test",
    }


class TestDomainAndSenderAnalyzer(unittest.TestCase):
    def test_correct_organization_domain_alignment(self):
        sub = _make_submission(email_address="Accounts@Example.INVALID.")
        ctx = _make_context(
            [
                {
                    "organization_name": "  example ltd ",
                    "authoritative_domains": ["example.invalid"],
                    "source_type": "SYNTHETIC_DEMO",
                    "source_reference": "ORG-001",
                    "is_synthetic": True,
                }
            ]
        )
        res = sender_analyzer.analyze(sub, ctx)
        self.assertEqual(res.status, "completed")
        org_findings = [f for f in res.findings if f.code == "ORG_DOMAIN_MISMATCH"]
        self.assertEqual(len(org_findings), 1)
        self.assertEqual(org_findings[0].status, "PASS")
        self.assertEqual(org_findings[0].severity, "INFO")
        self.assertIn("Domain alignment check passed", org_findings[0].summary)

    def test_authoritative_organization_domain_mismatch(self):
        sub = _make_submission(email_address="accounts@attacker.invalid")
        ctx = _make_context(
            [
                {
                    "organization_name": "Example Ltd",
                    "authoritative_domains": ["example.invalid"],
                    "source_type": "SYNTHETIC_DEMO",
                    "source_reference": "ORG-001",
                    "is_synthetic": True,
                }
            ]
        )
        res = sender_analyzer.analyze(sub, ctx)
        org_findings = [f for f in res.findings if f.code == "ORG_DOMAIN_MISMATCH"]
        self.assertEqual(len(org_findings), 1)
        self.assertEqual(org_findings[0].status, "FAIL")
        self.assertEqual(org_findings[0].severity, "HIGH")

    def test_missing_and_conflicting_organization_references(self):
        sub = _make_submission()
        # Missing reference (empty list)
        res_empty = sender_analyzer.analyze(sub, _make_context([]))
        self.assertEqual(res_empty.status, "partial")
        self.assertEqual(res_empty.findings[0].code, "ORG_REFERENCE_UNAVAILABLE")
        self.assertEqual(res_empty.findings[0].status, "UNKNOWN")
        self.assertEqual(res_empty.findings[0].severity, "INFO")

        # Absent reference source (None)
        res_none = sender_analyzer.analyze(sub, _make_context(None))
        self.assertEqual(res_none.status, "partial")
        self.assertEqual(res_none.findings[0].code, "ORG_REFERENCE_UNAVAILABLE")
        self.assertEqual(res_none.findings[0].status, "UNKNOWN")

        # Conflicting reference records for same organization
        res_conflict = sender_analyzer.analyze(
            sub,
            _make_context(
                [
                    {
                        "organization_name": "Example Ltd",
                        "authoritative_domains": ["example.invalid"],
                        "source_type": "SYNTHETIC_DEMO",
                        "source_reference": "ORG-001",
                        "is_synthetic": True,
                    },
                    {
                        "organization_name": "example ltd",
                        "authoritative_domains": ["other-example.invalid"],
                        "source_type": "SYNTHETIC_DEMO",
                        "source_reference": "ORG-002",
                        "is_synthetic": True,
                    },
                ]
            ),
        )
        self.assertEqual(res_conflict.status, "partial")
        self.assertEqual(res_conflict.findings[0].code, "ORG_REFERENCE_UNAVAILABLE")
        self.assertEqual(res_conflict.findings[0].status, "UNKNOWN")

    def test_valid_subdomains_and_misleading_substring_domains(self):
        self.assertTrue(
            domain_analyzer.is_exact_or_subdomain("mail.example.invalid", "example.invalid")
        )
        self.assertFalse(
            domain_analyzer.is_exact_or_subdomain("notexample.invalid", "example.invalid")
        )
        self.assertFalse(
            domain_analyzer.is_exact_or_subdomain(
                "example.invalid.evil.invalid", "example.invalid"
            )
        )

        # Subdomain matches authoritative domain
        sub_ok = _make_submission(email_address="billing@pay.example.invalid")
        ctx = _make_context(
            [
                {
                    "organization_name": "Example Ltd",
                    "authoritative_domains": ["example.invalid"],
                    "source_type": "SYNTHETIC_DEMO",
                    "source_reference": "ORG-001",
                    "is_synthetic": True,
                }
            ]
        )
        res_ok = sender_analyzer.analyze(sub_ok, ctx)
        self.assertEqual(res_ok.findings[0].status, "PASS")

        # Substring domain fails authoritative match
        sub_bad = _make_submission(email_address="billing@notexample.invalid")
        res_bad = sender_analyzer.analyze(sub_bad, ctx)
        org_f = [f for f in res_bad.findings if f.code == "ORG_DOMAIN_MISMATCH"][0]
        self.assertEqual(org_f.status, "FAIL")

    def test_lookalike_domain_and_display_name_mismatch(self):
        sub = _make_submission(
            email_address="accounts@examp1e.invalid",
            display_name="Accounts <accounts@example.invalid>",
        )
        ctx = _make_context(
            [
                {
                    "organization_name": "Example Ltd",
                    "authoritative_domains": ["example.invalid"],
                    "source_type": "SYNTHETIC_DEMO",
                    "source_reference": "ORG-001",
                    "is_synthetic": True,
                }
            ]
        )
        res = sender_analyzer.analyze(sub, ctx)
        codes = {f.code: f for f in res.findings}
        self.assertIn("DISPLAY_NAME_DOMAIN_MISMATCH", codes)
        self.assertEqual(codes["DISPLAY_NAME_DOMAIN_MISMATCH"].status, "FAIL")
        self.assertEqual(codes["DISPLAY_NAME_DOMAIN_MISMATCH"].severity, "MEDIUM")
        self.assertIn("LOOKALIKE_DOMAIN", codes)
        self.assertEqual(codes["LOOKALIKE_DOMAIN"].status, "FAIL")
        self.assertEqual(codes["LOOKALIKE_DOMAIN"].severity, "MEDIUM")

    def test_internationalized_domains(self):
        nd_unicode = domain_analyzer.normalize_domain("münchen.invalid.")
        self.assertTrue(nd_unicode.is_valid)
        self.assertTrue(nd_unicode.has_non_ascii)
        self.assertTrue(nd_unicode.is_punycode)
        self.assertEqual(nd_unicode.normalized, "xn--mnchen-3ya.invalid")

        # Punycode lookalike against authoritative domain
        res = domain_analyzer.detect_lookalike_domain(
            "xn--exmple-cva.invalid", ["example.invalid"]
        )
        self.assertTrue(res.is_lookalike)
        self.assertIn("punycode_xn_label", res.indicators)

    def test_malformed_and_oversized_email_input(self):
        for bad_email in ("", "not-an-email", "a@@b.invalid", "a" * 500 + "@example.invalid"):
            sub = _make_submission(email_address=bad_email)
            res = sender_analyzer.analyze(sub, _make_context([]))
            self.assertEqual(res.status, "partial")
            self.assertTrue(res.missing_information)


if __name__ == "__main__":
    unittest.main()
