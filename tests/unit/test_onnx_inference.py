"""Phase 5 regression & integration tests for ONNX Runtime INT8 inference."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from ml_engine import message_analyzer
from ml_engine.onnx_inference import OnnxModelSession, load_onnx_session
from ml_engine.schemas_m1 import validate_member1_module_result

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "ml_engine" / "models"
FIXTURES_DIR = REPO_ROOT / "data" / "fixtures"


def _sub(subject: str, body: str, sid: str = "P5-TEST") -> dict:
    base = json.loads((FIXTURES_DIR / "05_benign.json").read_text(encoding="utf-8"))["submission"]
    base["submission_id"] = sid
    base["content"]["subject"] = subject
    base["content"]["body"] = body
    return base


def test_onnx_manifests_checksums_and_session_reuse() -> None:
    for name in ("semantic_intent_onnx", "contextual_threat_onnx"):
        mdir = MODELS_DIR / name
        manifest = json.loads((mdir / "model_manifest.json").read_text(encoding="utf-8"))
        assert manifest["quantization_method"] == "dynamic_int8"
        assert manifest["artifact_sha256"]
        assert (mdir / "tokenizer.json").is_file()
        assert (mdir / "tokenizer_config.json").is_file()
        assert (mdir / "config.json").is_file()

        s1 = load_onnx_session(mdir, precision="int8", verify_checksum=True)
        s2 = load_onnx_session(mdir, precision="int8", verify_checksum=True)
        assert s1 is s2  # Session reuse verified
        assert s1.input_names == ["input_ids", "attention_mask"]
        assert s1.output_names == ["logits"]


def test_corrupted_onnx_artifact_detected_by_checksum(tmp_path: Path) -> None:
    src = MODELS_DIR / "semantic_intent_onnx"
    dst = tmp_path / "corrupted_onnx"
    shutil.copytree(src, dst)
    # Corrupt one byte in model_int8.onnx
    onnx_file = dst / "model_int8.onnx"
    data = bytearray(onnx_file.read_bytes())
    data[0] ^= 0xFF
    onnx_file.write_bytes(bytes(data))

    with pytest.raises(ValueError, match="checksum mismatch"):
        OnnxModelSession(dst, precision="int8", verify_checksum=True)


def test_unsupported_execution_provider_raises() -> None:
    with pytest.raises(RuntimeError, match="unavailable"):
        OnnxModelSession(
            MODELS_DIR / "semantic_intent_onnx",
            precision="int8",
            providers=["NonExistentGPUExecutionProvider"],
        )


def test_dynamic_sequence_lengths_and_batched_long_message_windows() -> None:
    sess = load_onnx_session(MODELS_DIR / "semantic_intent_onnx", precision="int8")
    short_plan = sess.build_contextual_windows("Send your OTP.", subject_prefix="Demo: ")
    long_text = "Quarterly infrastructure reliability summary and cloud service metrics for your review. " * 20
    long_plan = sess.build_contextual_windows(long_text, subject_prefix="Report: ")

    assert short_plan.total_windows == 1
    assert long_plan.total_windows >= 2
    p_short = sess.predict_batch_windows(short_plan.windows)
    p_long = sess.predict_batch_windows(long_plan.windows)
    assert p_short.shape == (1, 4)
    assert p_long.shape == (long_plan.windows_evaluated, 4)
    assert abs(float(p_short.sum()) - 1.0) < 1e-4


def test_inference_modes_and_independent_fallbacks() -> None:
    otp_sub = _sub("Urgent", "Please reply with your OTP now.")
    missing = Path("/tmp/nonexistent_onnx_p5")

    # 1. Explicit onnx_int8 mode
    r_int8 = message_analyzer.analyze(otp_sub, {"execution_mode": "test"}, inference_mode="onnx_int8")
    validate_member1_module_result(r_int8)
    assert r_int8.status == "completed"
    f_int8 = {f.code: f for f in r_int8.findings}
    assert f_int8["SECRET_DISCLOSURE_REQUEST"].status == "FAIL"
    assert f_int8["SECRET_DISCLOSURE_REQUEST"].severity == "CRITICAL"

    # 2. Explicit fallback mode -> deterministic rules + Naive Bayes
    r_fb = message_analyzer.analyze(otp_sub, {"execution_mode": "test"}, inference_mode="fallback")
    validate_member1_module_result(r_fb)
    f_fb = {f.code: f for f in r_fb.findings}
    assert f_fb["SECRET_DISCLOSURE_REQUEST"].status == "FAIL"
    assert f_fb["SECRET_DISCLOSURE_REQUEST"].observed_value.get("fallback_mode") == "deterministic_rules"
    assert f_fb["MESSAGE_CLASSIFIED_SUSPICIOUS"].observed_value.get("classifier_backend") == "naive_bayes"

    # 3. General classifier fails in strict onnx_int8 -> SECRET_DISCLOSURE_REQUEST still succeeds!
    r_indep = message_analyzer.analyze(
        otp_sub,
        {"execution_mode": "test"},
        contextual_onnx_dir=missing,
        inference_mode="onnx_int8",
    )
    validate_member1_module_result(r_indep)
    assert r_indep.status == "partial"
    assert [f.code for f in r_indep.findings] == ["SECRET_DISCLOSURE_REQUEST"]
    assert r_indep.findings[0].status == "FAIL"
