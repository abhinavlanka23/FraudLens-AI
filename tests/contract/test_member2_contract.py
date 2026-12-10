"""Contract v1.1 and shared fixture validation tests for Member 2."""

import json
import unittest
from pathlib import Path

from threat_intelligence import (
    behavioural_analyzer,
    sender_analyzer,
    technical_analyzer,
)
from threat_intelligence.contracts_compat import (
    CONTRACT_VERSION,
    MEMBER2_FAIL_SEVERITY_MAP,
    MEMBER2_FINDING_CODES,
    MISSING_ONLY_CODES,
    VALID_EVIDENCE_TYPES,
    VALID_FINDING_STATUSES,
    VALID_MODULE_STATUSES,
    VALID_SEVERITIES,
)

FIXTURES_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "fixtures"

REQUIRED_MODULE_KEYS = {
    "contract_version",
    "module_name",
    "status",
    "findings",
    "evidence",
    "missing_information",
    "model_metadata",
}
REQUIRED_FINDING_KEYS = {
    "finding_id",
    "code",
    "title",
    "severity",
    "status",
    "summary",
    "observed_value",
    "expected_or_baseline",
    "source_reference",
    "timestamp",
    "module_confidence",
}
REQUIRED_EVIDENCE_KEYS = {
    "evidence_id",
    "evidence_type",
    "description",
    "source_type",
    "source_reference",
    "observed_at",
}


class TestMember2ContractAndFixtures(unittest.TestCase):
    def _assert_module_result_valid(self, mod_dict, expected_module_name, prefix):
        self.assertEqual(set(mod_dict.keys()), REQUIRED_MODULE_KEYS)
        self.assertEqual(mod_dict["contract_version"], CONTRACT_VERSION)
        self.assertEqual(mod_dict["module_name"], expected_module_name)
        self.assertIn(mod_dict["status"], VALID_MODULE_STATUSES)
        self.assertIsInstance(mod_dict["missing_information"], list)
        self.assertTrue(all(isinstance(m, str) for m in mod_dict["missing_information"]))
        self.assertIsNone(mod_dict["model_metadata"])

        seen_fids = set()
        for f in mod_dict["findings"]:
            self.assertEqual(set(f.keys()), REQUIRED_FINDING_KEYS)
            self.assertTrue(f["finding_id"].startswith(prefix))
            self.assertNotIn(f["finding_id"], seen_fids)
            seen_fids.add(f["finding_id"])
            self.assertIn(f["code"], MEMBER2_FINDING_CODES)
            self.assertIn(f["status"], VALID_FINDING_STATUSES)
            self.assertIn(f["severity"], VALID_SEVERITIES)
            if f["code"] in MISSING_ONLY_CODES:
                self.assertEqual(f["status"], "UNKNOWN")
            if f["status"] == "FAIL":
                self.assertEqual(f["severity"], MEMBER2_FAIL_SEVERITY_MAP[f["code"]])
            else:
                self.assertEqual(f["severity"], "INFO")

        seen_eids = set()
        for e in mod_dict["evidence"]:
            self.assertEqual(set(e.keys()), REQUIRED_EVIDENCE_KEYS)
            self.assertTrue(e["evidence_id"].startswith(prefix))
            self.assertNotIn(e["evidence_id"], seen_eids)
            seen_eids.add(e["evidence_id"])
            self.assertIn(e["evidence_type"], VALID_EVIDENCE_TYPES)

    def test_shared_fixture_04_mailbox_session(self):
        data = json.loads((FIXTURES_DIR / "04_mailbox_session.json").read_text("utf-8"))
        sub = data["submission"]
        ctx = data["analysis_context"]

        snd = sender_analyzer.analyze(sub, ctx).to_dict()
        tech = technical_analyzer.analyze(sub, ctx).to_dict()
        beh = behavioural_analyzer.analyze(sub, ctx).to_dict()

        self._assert_module_result_valid(snd, "sender_intelligence", "SND-")
        self._assert_module_result_valid(tech, "technical_intelligence", "TECH-")
        self._assert_module_result_valid(beh, "behavioural_intelligence", "BEH-")

        # Behavioural module must emit the two HIGH/FAIL findings
        beh_fails = {f["code"]: f for f in beh["findings"] if f["status"] == "FAIL"}
        self.assertEqual(
            set(beh_fails.keys()),
            {"SUSPICIOUS_FORWARDING_RULE", "ANOMALOUS_SESSION"},
        )
        self.assertEqual(beh_fails["SUSPICIOUS_FORWARDING_RULE"]["severity"], "HIGH")
        self.assertEqual(beh_fails["ANOMALOUS_SESSION"]["severity"], "HIGH")

        # Technical module must emit required UNKNOWNs for missing headers
        tech_unknowns = {f["code"] for f in tech["findings"] if f["status"] == "UNKNOWN"}
        self.assertEqual(
            tech_unknowns, {"AUTH_HEADERS_MISSING", "SPF_DKIM_DMARC_RESULT"}
        )

    def test_shared_fixture_05_benign(self):
        data = json.loads((FIXTURES_DIR / "05_benign.json").read_text("utf-8"))
        sub = data["submission"]
        ctx = data["analysis_context"]

        snd = sender_analyzer.analyze(sub, ctx).to_dict()
        tech = technical_analyzer.analyze(sub, ctx).to_dict()
        beh = behavioural_analyzer.analyze(sub, ctx).to_dict()

        self._assert_module_result_valid(snd, "sender_intelligence", "SND-")
        self._assert_module_result_valid(tech, "technical_intelligence", "TECH-")
        self._assert_module_result_valid(beh, "behavioural_intelligence", "BEH-")

        all_findings = snd["findings"] + tech["findings"] + beh["findings"]
        self.assertFalse(any(f["status"] == "FAIL" for f in all_findings))
        tech_unknowns = {f["code"] for f in tech["findings"] if f["status"] == "UNKNOWN"}
        self.assertEqual(
            tech_unknowns, {"AUTH_HEADERS_MISSING", "SPF_DKIM_DMARC_RESULT"}
        )


if __name__ == "__main__":
    unittest.main()
