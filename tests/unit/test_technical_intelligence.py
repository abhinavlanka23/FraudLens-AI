"""Unit tests for url_analyzer.py, email_header_parser.py, and technical_analyzer.py."""

import unittest

from threat_intelligence import email_header_parser, technical_analyzer, url_analyzer


def _make_submission(*, channel="email", urls=None, raw_headers=None):
    return {
        "contract_version": "1.1",
        "submission_id": "TEST-TECH-01",
        "submitted_at": "2026-12-10T15:00:00Z",
        "channel": channel,
        "content": {
            "subject": "Test",
            "body": "Body",
            "urls": urls if urls is not None else [],
            "raw_headers": raw_headers,
        },
        "sender": {"sender_id": "SENDER-01", "email_address": "a@example.invalid"},
        "context": {},
        "attachments": [],
        "provenance": {"input_mode": "test_fixture", "is_synthetic_demo": True},
    }


class TestTechnicalIntelligence(unittest.TestCase):
    def test_ip_based_urls(self):
        v4 = url_analyzer.analyze_url("http://198.51.100.10/login")
        self.assertTrue(v4.is_suspicious)
        self.assertIn("ip_literal_host", v4.features)

        v6 = url_analyzer.analyze_url("http://[2001:db8::1]/login")
        self.assertTrue(v6.is_suspicious)
        self.assertIn("ip_literal_host", v6.features)

    def test_url_embedded_userinfo(self):
        res = url_analyzer.analyze_url("https://example.invalid:pass@other.invalid/auth")
        self.assertTrue(res.is_suspicious)
        self.assertIn("embedded_userinfo_in_url", res.features)

    def test_malformed_empty_and_oversized_urls(self):
        empty = url_analyzer.analyze_url("   ")
        self.assertFalse(empty.is_valid)

        oversized = url_analyzer.analyze_url("https://example.invalid/" + "a" * 5000)
        self.assertFalse(oversized.is_valid)
        self.assertTrue(oversized.is_suspicious)
        self.assertIn("oversized_url", oversized.features)

        bad_port = url_analyzer.analyze_url("https://example.invalid:99999/test")
        self.assertTrue(bad_port.is_suspicious)
        self.assertIn("invalid_port_syntax", bad_port.features)

    def test_missing_email_headers(self):
        sub = _make_submission(channel="email", raw_headers=None)
        res = technical_analyzer.analyze(sub, {})
        self.assertEqual(res.status, "partial")
        codes = [f.code for f in res.findings]
        self.assertIn("AUTH_HEADERS_MISSING", codes)
        self.assertEqual(codes.count("SPF_DKIM_DMARC_RESULT"), 3)
        for f in res.findings:
            self.assertEqual(f.status, "UNKNOWN")
            self.assertEqual(f.severity, "INFO")

    def test_untrusted_authentication_claims_cannot_establish_pass(self):
        headers = (
            "From: accounts@example.invalid\n"
            "Authentication-Results: mx.local; spf=pass; dkim=pass; dmarc=fail\n"
        )
        sub = _make_submission(channel="email", raw_headers=headers)
        res = technical_analyzer.analyze(sub, {})
        mech_findings = {
            f.observed_value["mechanism"]: f
            for f in res.findings
            if f.code == "SPF_DKIM_DMARC_RESULT"
        }
        self.assertEqual(set(mech_findings.keys()), {"spf", "dkim", "dmarc"})
        # Untrusted 'pass' claims must remain UNKNOWN
        self.assertEqual(mech_findings["spf"].status, "UNKNOWN")
        self.assertEqual(mech_findings["spf"].severity, "INFO")
        self.assertEqual(mech_findings["spf"].observed_value["claimed_result"], "pass")
        self.assertFalse(mech_findings["spf"].observed_value["trusted_provenance"])
        self.assertEqual(mech_findings["dkim"].status, "UNKNOWN")
        # 'fail' claim is reported as FAIL MEDIUM
        self.assertEqual(mech_findings["dmarc"].status, "FAIL")
        self.assertEqual(mech_findings["dmarc"].severity, "MEDIUM")

    def test_oversized_raw_headers(self):
        huge = "X-Pad: " + ("A" * 70000)
        parsed = email_header_parser.parse_email_headers(huge)
        self.assertIsNotNone(parsed.parse_error)
        self.assertTrue(all(o.effective_status == "UNKNOWN" for o in parsed.observations))

    def test_multiple_auth_headers_fail_not_masked_by_pass(self):
        headers = (
            "Authentication-Results: forged.local; spf=pass; dkim=pass\n"
            "Authentication-Results: mx.local; spf=fail; dkim=pass; dmarc=fail\n"
        )
        parsed = email_header_parser.parse_email_headers(headers)
        by_mech = {o.mechanism: o for o in parsed.observations}
        self.assertEqual(by_mech["spf"].effective_status, "FAIL")
        self.assertEqual(by_mech["dkim"].effective_status, "UNKNOWN")
        self.assertEqual(by_mech["dmarc"].effective_status, "FAIL")

    def test_malformed_ipv6_urls_do_not_crash(self):
        for bad_url in ("http://[::1/path", "http://example.invalid]/path", "http://[::1]:abc/"):
            res = url_analyzer.analyze_url(bad_url)
            self.assertTrue(res.is_suspicious)


if __name__ == "__main__":
    unittest.main()
