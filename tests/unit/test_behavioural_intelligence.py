"""Unit tests for mailbox_event_analyzer.py, session_analyzer.py, and behavioural_analyzer.py."""

import unittest

from threat_intelligence import behavioural_analyzer


def _make_submission(
    *,
    sender_id="SENDER-01",
    email="accounts@example.invalid",
    submitted_at="2026-12-10T15:00:00Z",
    financial=True,
):
    ctx = (
        {
            "vendor_id": "VENDOR-101",
            "invoice_id": "INV-104",
            "beneficiary_id": "BEN-001",
            "amount_minor": 3200000,
            "currency": "INR",
        }
        if financial
        else {}
    )
    return {
        "contract_version": "1.1",
        "submission_id": "TEST-BEH-01",
        "submitted_at": submitted_at,
        "channel": "email",
        "content": {"subject": "Test", "body": "Body", "urls": [], "raw_headers": None},
        "sender": {
            "sender_id": sender_id,
            "display_name": "Accounts Team",
            "email_address": email,
        },
        "context": ctx,
        "attachments": [],
        "provenance": {"input_mode": "test_fixture", "is_synthetic_demo": True},
    }


def _make_context(*, mailbox_events=None, session_events=None):
    return {
        "mailbox_events": mailbox_events,
        "session_events": session_events,
        "erp_master_data_events": [],
        "payment_history": [],
        "organization_reference_data": [],
        "execution_mode": "test",
    }


class TestBehaviouralIntelligence(unittest.TestCase):
    def test_suspicious_external_forwarding_and_hidden_rule(self):
        sub = _make_submission()
        ctx = _make_context(
            mailbox_events=[
                {
                    "event_id": "EV-HIDDEN",
                    "event_type": "FORWARDING_RULE_MODIFIED",
                    "actor_id": "SENDER-01",
                    "occurred_at": "2026-12-10T10:00:00Z",
                    "rule": {
                        "destination": "drop@other.invalid",
                        "actions": ["FORWARD"],
                        "conditions": [],
                        "is_hidden": True,
                    },
                    "source_type": "SYNTHETIC_DEMO",
                    "source_reference": "MAIL-02",
                }
            ],
            session_events=[],
        )
        res = behavioural_analyzer.analyze(sub, ctx)
        self.assertEqual(res.status, "completed")
        self.assertEqual(len(res.findings), 1)
        self.assertEqual(res.findings[0].code, "SUSPICIOUS_FORWARDING_RULE")
        self.assertEqual(res.findings[0].status, "FAIL")
        self.assertEqual(res.findings[0].severity, "HIGH")

    def test_benign_internal_forwarding_and_rule_deletion(self):
        sub = _make_submission()
        ctx = _make_context(
            mailbox_events=[
                {
                    "event_id": "EV-INT",
                    "event_type": "FORWARDING_RULE_CREATED",
                    "actor_id": "SENDER-01",
                    "occurred_at": "2026-12-10T10:00:00Z",
                    "rule": {
                        "destination": "backup@example.invalid",
                        "actions": ["FORWARD"],
                        "conditions": ["contains:invoice"],
                        "is_hidden": False,
                    },
                    "source_type": "SYNTHETIC_DEMO",
                    "source_reference": "MAIL-03",
                },
                {
                    "event_id": "EV-DEL",
                    "event_type": "FORWARDING_RULE_DELETED",
                    "actor_id": "SENDER-01",
                    "occurred_at": "2026-12-10T11:00:00Z",
                    "rule": {
                        "destination": "external@other.invalid",
                        "actions": ["FORWARD", "DELETE"],
                        "conditions": ["contains:invoice"],
                        "is_hidden": True,
                    },
                    "source_type": "SYNTHETIC_DEMO",
                    "source_reference": "MAIL-04",
                },
            ],
            session_events=[],
        )
        res = behavioural_analyzer.analyze(sub, ctx)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.findings, [])

    def test_unfamiliar_device_vs_missing_ip_baseline(self):
        sub = _make_submission()
        # Unfamiliar device -> FAIL HIGH
        ctx_dev = _make_context(
            mailbox_events=[],
            session_events=[
                {
                    "event_id": "SE-DEV",
                    "event_type": "LOGIN_SUCCESS",
                    "actor_id": "SENDER-01",
                    "occurred_at": "2026-12-10T12:00:00Z",
                    "ip_address": "203.0.113.10",
                    "device_id": "DEV-NEW",
                    "device_known": "no",
                    "geo_context": "unknown",
                    "source_type": "SYNTHETIC_DEMO",
                    "source_reference": "IDP-01",
                }
            ],
        )
        res_dev = behavioural_analyzer.analyze(sub, ctx_dev)
        self.assertEqual(res_dev.findings[0].code, "ANOMALOUS_SESSION")
        self.assertEqual(res_dev.findings[0].status, "FAIL")
        self.assertEqual(res_dev.findings[0].severity, "HIGH")

        # IP only without baseline and device_known=unknown -> UNKNOWN INFO
        ctx_ip = _make_context(
            mailbox_events=[],
            session_events=[
                {
                    "event_id": "SE-IP",
                    "event_type": "LOGIN_SUCCESS",
                    "actor_id": "SENDER-01",
                    "occurred_at": "2026-12-10T12:00:00Z",
                    "ip_address": "203.0.113.99",
                    "device_id": "DEV-1",
                    "device_known": "unknown",
                    "geo_context": "unknown",
                    "source_type": "SYNTHETIC_DEMO",
                    "source_reference": "IDP-02",
                }
            ],
        )
        res_ip = behavioural_analyzer.analyze(sub, ctx_ip)
        self.assertEqual(res_ip.status, "partial")
        self.assertEqual(res_ip.findings[0].status, "UNKNOWN")
        self.assertEqual(res_ip.findings[0].severity, "INFO")

    def test_missing_actor_linkage_and_missing_timestamps(self):
        sub = _make_submission()
        ctx = _make_context(
            mailbox_events=[
                {
                    "event_id": "EV-NO-ACTOR",
                    "event_type": "FORWARDING_RULE_CREATED",
                    "actor_id": None,
                    "occurred_at": "2026-12-10T12:00:00Z",
                    "rule": {},
                    "source_type": "SYNTHETIC_DEMO",
                    "source_reference": "MAIL-05",
                }
            ],
            session_events=[
                {
                    "event_id": "SE-NO-TS",
                    "event_type": "LOGIN_SUCCESS",
                    "actor_id": "SENDER-01",
                    "occurred_at": None,
                    "device_known": "no",
                    "source_type": "SYNTHETIC_DEMO",
                    "source_reference": "IDP-03",
                }
            ],
        )
        res = behavioural_analyzer.analyze(sub, ctx)
        self.assertEqual(res.status, "partial")
        self.assertTrue(all(f.status == "UNKNOWN" for f in res.findings))
        self.assertEqual(len(res.missing_information), 2)

    def test_future_events_and_outside_window_excluded(self):
        sub = _make_submission(submitted_at="2026-12-10T15:00:00Z")
        ctx = _make_context(
            mailbox_events=[
                {
                    "event_id": "EV-FUTURE",
                    "event_type": "FORWARDING_RULE_CREATED",
                    "actor_id": "SENDER-01",
                    "occurred_at": "2026-12-10T16:00:00Z",  # 1h in future
                    "rule": {
                        "destination": "external@other.invalid",
                        "actions": ["FORWARD", "DELETE"],
                        "conditions": ["contains:invoice"],
                        "is_hidden": True,
                    },
                    "source_type": "SYNTHETIC_DEMO",
                    "source_reference": "MAIL-FUT",
                },
                {
                    "event_id": "EV-OLD",
                    "event_type": "FORWARDING_RULE_CREATED",
                    "actor_id": "SENDER-01",
                    "occurred_at": "2026-12-07T14:59:59Z",  # > 48h ago
                    "rule": {
                        "destination": "external@other.invalid",
                        "actions": ["FORWARD", "DELETE"],
                        "conditions": ["contains:invoice"],
                        "is_hidden": True,
                    },
                    "source_type": "SYNTHETIC_DEMO",
                    "source_reference": "MAIL-OLD",
                },
            ],
            session_events=[],
        )
        res = behavioural_analyzer.analyze(sub, ctx)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.findings, [])

    def test_non_financial_request_does_not_fail(self):
        sub = _make_submission(financial=False)
        ctx = _make_context(
            mailbox_events=[],
            session_events=[
                {
                    "event_id": "SE-DEV",
                    "event_type": "LOGIN_SUCCESS",
                    "actor_id": "SENDER-01",
                    "occurred_at": "2026-12-10T12:00:00Z",
                    "device_known": "no",
                    "source_type": "SYNTHETIC_DEMO",
                    "source_reference": "IDP-NF",
                }
            ],
        )
        res = behavioural_analyzer.analyze(sub, ctx)
        self.assertEqual(res.findings[0].status, "NOT_APPLICABLE")
        self.assertEqual(res.findings[0].severity, "INFO")

    def test_unavailable_vs_empty_event_sources(self):
        sub = _make_submission()
        res_unavail = behavioural_analyzer.analyze(
            sub, _make_context(mailbox_events=None, session_events=None)
        )
        self.assertEqual(res_unavail.status, "partial")
        self.assertEqual(len(res_unavail.missing_information), 2)

        res_empty = behavioural_analyzer.analyze(
            sub, _make_context(mailbox_events=[], session_events=[])
        )
        self.assertEqual(res_empty.status, "completed")
        self.assertEqual(res_empty.missing_information, [])
        self.assertEqual(res_empty.findings, [])

    def test_known_device_login_is_clean_and_display_name_not_matched(self):
        sub = _make_submission(sender_id="SENDER-01")
        ctx = _make_context(
            mailbox_events=[
                {
                    "event_id": "EV-OTHER",
                    "event_type": "FORWARDING_RULE_CREATED",
                    "actor_id": "Accounts Team",  # matches display_name, NOT sender_id
                    "occurred_at": "2026-12-10T10:00:00Z",
                    "rule": {
                        "destination": "external@other.invalid",
                        "actions": ["FORWARD", "DELETE"],
                        "conditions": ["contains:invoice"],
                        "is_hidden": True,
                    },
                    "source_type": "SYNTHETIC_DEMO",
                    "source_reference": "MAIL-DISP",
                }
            ],
            session_events=[
                {
                    "event_id": "SE-KNOWN",
                    "event_type": "LOGIN_SUCCESS",
                    "actor_id": "SENDER-01",
                    "occurred_at": "2026-12-10T12:00:00Z",
                    "ip_address": "198.51.100.1",
                    "device_id": "DEV-KNOWN",
                    "device_known": "yes",
                    "geo_context": "office",
                    "source_type": "SYNTHETIC_DEMO",
                    "source_reference": "IDP-KNOWN",
                }
            ],
        )
        res = behavioural_analyzer.analyze(sub, ctx)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.findings, [])


if __name__ == "__main__":
    unittest.main()
