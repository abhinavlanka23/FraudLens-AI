"""Compatibility tests verifying Member 1 adapters accept Pydantic models,
external dataclasses, duck-typed objects, and raw dicts seamlessly.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from ml_engine.financial_analyzer import analyze as analyze_financial
from ml_engine.message_analyzer import analyze as analyze_message
from ml_engine.schemas_m1 import validate_member1_module_result


FIXTURES_DIR = Path(__file__).resolve().parents[2] / "data" / "fixtures"


class _MockChannelEnum(str, Enum):
    EMAIL = "email"


class _MockPydanticV2Model:
    """Mimics a Pydantic v2 BaseModel with model_dump(mode=...) and Enum/datetime values."""

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def model_dump(self, *, mode: str = "python") -> dict:
        if mode == "json":
            return json.loads(json.dumps(self._payload))
        return dict(self._payload)


class _MockPydanticV1Model:
    """Mimics a Pydantic v1 BaseModel with .dict()."""

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def dict(self) -> dict:
        return dict(self._payload)


@dataclass
class _ExternalSubmissionDC:
    contract_version: str
    submission_id: str
    submitted_at: datetime
    channel: Enum
    content: dict
    sender: dict
    context: dict
    attachments: list
    provenance: dict


def _dict_to_namespace(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(
            **{k: _dict_to_namespace(v) for k, v in obj.items()}
        )
    if isinstance(obj, list):
        return [_dict_to_namespace(item) for item in obj]
    return obj


class TestAdapterCompatibility(unittest.TestCase):
    def _load(self, fname: str) -> tuple[dict, dict]:
        payload = json.loads((FIXTURES_DIR / fname).read_text(encoding="utf-8"))
        return payload["submission"], payload["analysis_context"]

    def test_accepts_pydantic_v2_v1_external_dataclass_and_duck_typed_objects(self) -> None:
        sub_dict, ctx_dict = self._load("02_new_beneficiary.json")
        baseline_msg = analyze_message(sub_dict, ctx_dict).to_dict()
        baseline_fin = analyze_financial(sub_dict, ctx_dict).to_dict()

        # 1. Pydantic v2-style wrapper (with Enum + datetime in python-mode dump)
        sub_py_mode = dict(sub_dict)
        sub_py_mode["channel"] = _MockChannelEnum.EMAIL
        sub_py_mode["submitted_at"] = datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc)
        p2_sub = _MockPydanticV2Model(sub_py_mode)
        p2_ctx = _MockPydanticV2Model(ctx_dict)

        res_msg_p2 = analyze_message(p2_sub, p2_ctx)
        res_fin_p2 = analyze_financial(p2_sub, p2_ctx)
        validate_member1_module_result(res_msg_p2)
        validate_member1_module_result(res_fin_p2)
        self.assertEqual(res_msg_p2.to_dict(), baseline_msg)
        self.assertEqual(res_fin_p2.model_dump(), baseline_fin)

        # 2. Pydantic v1-style wrapper
        p1_sub = _MockPydanticV1Model(sub_dict)
        p1_ctx = _MockPydanticV1Model(ctx_dict)
        self.assertEqual(analyze_message(p1_sub, p1_ctx).to_dict(), baseline_msg)
        self.assertEqual(analyze_financial(p1_sub, p1_ctx).to_dict(), baseline_fin)

        # 3. External dataclass (not schemas_m1.Submission)
        ext_dc = _ExternalSubmissionDC(
            contract_version=sub_dict["contract_version"],
            submission_id=sub_dict["submission_id"],
            submitted_at=datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc),
            channel=_MockChannelEnum.EMAIL,
            content=sub_dict["content"],
            sender=sub_dict["sender"],
            context=sub_dict["context"],
            attachments=sub_dict["attachments"],
            provenance=sub_dict["provenance"],
        )
        self.assertEqual(analyze_message(ext_dc, ctx_dict).to_dict(), baseline_msg)
        self.assertEqual(analyze_financial(ext_dc, ctx_dict).to_dict(), baseline_fin)

        # 4. Arbitrary duck-typed SimpleNamespace objects
        ns_sub = _dict_to_namespace(sub_dict)
        ns_ctx = _dict_to_namespace(ctx_dict)
        self.assertEqual(analyze_message(ns_sub, ns_ctx).to_dict(), baseline_msg)
        self.assertEqual(analyze_financial(ns_sub, ns_ctx).to_dict(), baseline_fin)


if __name__ == "__main__":
    unittest.main()
