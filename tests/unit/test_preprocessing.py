"""Unit tests for preprocessing, tokenization, and secret disclosure detection."""

import unittest

from ml_engine.preprocessing import (
    detect_secret_disclosure_request,
    normalize_text,
    preprocess_text,
    tokenize,
)


class TestPreprocessing(unittest.TestCase):
    def test_preserves_original_text_and_normalizes_deterministically(self) -> None:
        raw = "URGENT! Claim £1,000 at https://example.invalid/win now!!"
        result = preprocess_text(raw)
        self.assertEqual(result.original_text, raw)
        self.assertIn("__url__", result.normalized_text)
        self.assertIn("__curr__", result.normalized_text)
        self.assertEqual(result.tokens, tokenize(raw))

    def test_empty_and_punctuation_only_text(self) -> None:
        self.assertEqual(normalize_text(""), "")
        self.assertEqual(normalize_text(None), "")
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize(None), [])
        self.assertEqual(tokenize("!!! ... --- ??? $$$"), [])

    def test_ngram_tokenization(self) -> None:
        tokens = tokenize("Pay invoice now", ngram_range=(1, 2))
        self.assertEqual(tokens, ["pay", "invoice", "now", "pay invoice", "invoice now"])

    def test_secret_disclosure_request_positive_cases(self) -> None:
        cases = [
            ("Demo", "Please reply with your OTP now."),
            ("Security Check", "Send me your password to unlock your account."),
            ("Action needed", "Could you share your recovery code asap?"),
            ("Verify", "Enter your UPI PIN to receive the refund."),
        ]
        for subject, body in cases:
            with self.subTest(body=body):
                res = detect_secret_disclosure_request(subject, body)
                self.assertTrue(res.detected, msg=f"Expected detection for: {body}")
                self.assertTrue(len(res.secret_types) >= 1)

    def test_secret_disclosure_ignores_mere_mention_and_warnings(self) -> None:
        non_requests = [
            ("OTP", "Your OTP is 482910. Do not share this OTP with anyone."),
            ("Security alert", "We will never ask for your password or PIN."),
            ("Notice", "Your verification code has expired."),
            ("Meeting", "The meeting is at 10 tomorrow."),
            (
                "SMS",
                "Your electricity connection will be disconnected today. Pay the pending amount immediately using this link to avoid service termination. You don't have to send OTP which was sent to you.",
            ),
            ("Notice", "You do not need to share your password or PIN."),
            ("Notice", "There is no need to provide your OTP."),
        ]
        for subject, body in non_requests:
            with self.subTest(body=body):
                res = detect_secret_disclosure_request(subject, body)
                self.assertFalse(res.detected, msg=f"False positive for: {body}")


if __name__ == "__main__":
    unittest.main()
