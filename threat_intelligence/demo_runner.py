"""Standalone CLI demonstration runner for FraudLens AI v1.1 (Member 2).

Runs the three Member 2 modules (sender_intelligence, technical_intelligence,
behavioural_intelligence) locally against synthetic fixtures without any
network access, API keys, or external accounts.

Usage:
    python3 -m threat_intelligence.demo_runner
    python3 -m threat_intelligence.demo_runner --json
    python3 -m threat_intelligence.demo_runner --scenario 04_mailbox_session
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from threat_intelligence import (
    behavioural_analyzer,
    sender_analyzer,
    technical_analyzer,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "data" / "fixtures"


def _load_scenarios() -> List[Tuple[str, str, Dict[str, Any], Dict[str, Any]]]:
    """Load synthetic demonstration scenarios from data/fixtures/."""
    scenarios: List[Tuple[str, str, Dict[str, Any], Dict[str, Any]]] = []

    m2_path = FIXTURES_DIR / "m2_demo_scenarios.json"
    if m2_path.exists():
        data = json.loads(m2_path.read_text(encoding="utf-8"))
        for item in data.get("scenarios", []):
            scenarios.append(
                (
                    item["name"],
                    item["title"],
                    item["submission"],
                    item["analysis_context"],
                )
            )

    for fname, title in (
        (
            "04_mailbox_session.json",
            "Shared Fixture 04: Suspicious Mailbox Forwarding & Unfamiliar-Device Login (with Missing Headers)",
        ),
        (
            "05_benign.json",
            "Shared Fixture 05: Benign Email with Missing Optional Headers",
        ),
    ):
        fpath = FIXTURES_DIR / fname
        if fpath.exists():
            data = json.loads(fpath.read_text(encoding="utf-8"))
            scenarios.append(
                (
                    fname.replace(".json", ""),
                    title,
                    data["submission"],
                    data["analysis_context"],
                )
            )

    return scenarios


def run_member2_modules(
    submission: Dict[str, Any], analysis_context: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Execute all three Member 2 adapters and return serialized ModuleResults."""
    results = [
        sender_analyzer.analyze(submission, analysis_context).to_dict(),
        technical_analyzer.analyze(submission, analysis_context).to_dict(),
        behavioural_analyzer.analyze(submission, analysis_context).to_dict(),
    ]
    return results


def _print_readable(
    name: str, title: str, results: List[Dict[str, Any]]
) -> None:
    print("=" * 78)
    print(f"SCENARIO: {title} [{name}] (SYNTHETIC DEMO)")
    print("=" * 78)
    for mod in results:
        print(
            f"\n  Module: {mod['module_name']} | Status: {mod['status']} | "
            f"Contract: v{mod['contract_version']}"
        )
        if not mod["findings"]:
            print("    Findings: (none)")
        for f in mod["findings"]:
            print(
                f"    - [{f['finding_id']}] {f['code']} | "
                f"status={f['status']} | severity={f['severity']}"
            )
            print(f"      Summary: {f['summary']}")
            print(
                f"      Source: {f['source_reference']} | Timestamp: {f['timestamp']}"
            )
        if mod["evidence"]:
            print(f"    Evidence ({len(mod['evidence'])}):")
            for e in mod["evidence"]:
                print(
                    f"      * [{e['evidence_id']}] ({e['evidence_type']}/{e['source_type']}) "
                    f"{e['description']} [ref={e['source_reference']}]"
                )
        if mod["missing_information"]:
            print("    Missing information:")
            for m in mod["missing_information"]:
                print(f"      ! {m}")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="FraudLens AI v1.1 Member 2 Standalone Demonstration Runner"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output complete Contract v1.1 JSON instead of readable summary.",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default=None,
        help="Run only a specific scenario by name.",
    )
    args = parser.parse_args()

    scenarios = _load_scenarios()
    if args.scenario:
        scenarios = [s for s in scenarios if s[0] == args.scenario]
        if not scenarios:
            print(f"Unknown scenario: {args.scenario}")
            return 1

    all_outputs: List[Dict[str, Any]] = []
    for name, title, sub, ctx in scenarios:
        mod_results = run_member2_modules(sub, ctx)
        if args.json:
            all_outputs.append(
                {
                    "scenario": name,
                    "title": title,
                    "submission_id": sub["submission_id"],
                    "is_synthetic_demo": sub["provenance"]["is_synthetic_demo"],
                    "module_results": mod_results,
                }
            )
        else:
            _print_readable(name, title, mod_results)

    if args.json:
        print(json.dumps(all_outputs, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
