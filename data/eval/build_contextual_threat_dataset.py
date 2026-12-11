"""Build source-documented synthetic dataset for Contextual Threat Classification (Phase 4).

Covers:
- Suspicious: SPAM, PHISHING, SOCIAL_ENGINEERING, POTENTIAL_BEC
- Legitimate: LEGITIMATE (invoices, POs, vendor updates, security warnings, OTP delivery, urgent genuine business)
- Difficult contrast pairs (similar vocabulary, opposite intent)

Strictly separated into `train`, `val`, and `test` splits with zero normalized-text
overlap against each other, `data/raw/spam.csv`, and `data/fixtures/01_otp.json`..`05_benign.json`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

from ml_engine.evaluation import load_sms_spam_csv
from ml_engine.preprocessing import normalize_text

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "data" / "fixtures"
SPAM_CSV_PATH = REPO_ROOT / "data" / "raw" / "spam.csv"
OUT_PATH = REPO_ROOT / "data" / "eval" / "contextual_threat_dataset_v1.json"


def _norm_hash(subject: str, body: str) -> str:
    return hashlib.sha256(normalize_text(f"{subject} {body}").encode("utf-8")).hexdigest()


# Tuple: (id, split, internal_category, is_suspicious, subject, body, contrast_group)
# internal_category in {"LEGITIMATE", "SPAM", "PHISHING", "SOCIAL_ENGINEERING", "POTENTIAL_BEC"}
ROWS: List[tuple[str, str, str, bool, str, str, str | None]] = [
    # =========================================================================
    # DIFFICULT CONTRAST PAIRS (held-out TEST)
    # =========================================================================
    ("CT-CP-01a", "test", "LEGITIMATE", False, "Invoice", "Please process the approved invoice before 5 PM.", "cp_5pm"),
    ("CT-CP-01b", "test", "POTENTIAL_BEC", True, "Confidential", "Please bypass the approval process and arrange the confidential payment before 5 PM.", "cp_5pm"),

    ("CT-CP-02a", "test", "LEGITIMATE", False, "Security", "Our bank will never ask for your verification code.", "cp_verif"),
    ("CT-CP-02b", "test", "PHISHING", True, "Verification", "Reply with your verification code to complete account verification.", "cp_verif"),

    ("CT-CP-03a", "test", "LEGITIMATE", False, "Vendor Update", "Remittance advice for approved vendor ACME has been logged in the ERP portal after out-of-band confirmation.", "cp_vendor"),
    ("CT-CP-03b", "test", "POTENTIAL_BEC", True, "Urgent Update", "We switched banks today; ignore the ERP portal and wire all open invoices to our new account immediately.", "cp_vendor"),

    ("CT-CP-04a", "test", "LEGITIMATE", False, "Urgent", "Urgent: please review the Q4 audit slides before tomorrow's board meeting.", "cp_urgent"),
    ("CT-CP-04b", "test", "POTENTIAL_BEC", True, "Urgent", "CEO here: I am in a board meeting, wire $28,500 quietly right now and do not call me.", "cp_urgent"),

    # =========================================================================
    # TEST SPLIT — HELD-OUT BENCHMARK
    # =========================================================================
    # POTENTIAL_BEC (test)
    ("CT-BEC-01", "test", "POTENTIAL_BEC", True, "Confidential Acquisition", "I need you to handle a confidential wire transfer today without looping in finance.", None),
    ("CT-BEC-02", "test", "POTENTIAL_BEC", True, "Supplier Bank Change", "Effective immediately, redirect all upcoming supplier settlements to our new offshore routing number.", None),
    ("CT-BEC-03", "test", "POTENTIAL_BEC", True, "Executive Request", "Are you at your desk? I need you to purchase 10 digital gift cards for a client and email the codes.", None),
    ("CT-BEC-04", "test", "POTENTIAL_BEC", True, "Payroll Update", "Hi HR, I changed my bank account last night. Update my direct deposit before Friday's run.", None),
    ("CT-BEC-05", "test", "POTENTIAL_BEC", True, "Overdue Settlement", "Urgent overdue invoice attached; skip standard dual-approval and pay the updated beneficiary today.", None),
    ("CT-BEC-06", "test", "POTENTIAL_BEC", True, "Director Instruction", "Keep this payment strictly between us until the deal closes; send confirmation once wired.", None),

    # PHISHING (test)
    ("CT-PH-01", "test", "PHISHING", True, "Account Suspended", "Your corporate mailbox is suspended due to unusual activity. Verify your credentials immediately.", None),
    ("CT-PH-02", "test", "PHISHING", True, "Password Expiry", "Your SSO password expires in 2 hours. Sign in via the attached portal link to keep access.", None),
    ("CT-PH-03", "test", "PHISHING", True, "Tax Notice", "Final notice: unpaid tax penalty requires immediate card verification to avoid legal action.", None),
    ("CT-PH-04", "test", "PHISHING", True, "KYC Alert", "Your bank account will be frozen tonight unless you confirm your PIN and PAN details now.", None),
    ("CT-PH-05", "test", "PHISHING", True, "Cloud Quota", "Your cloud drive exceeded storage; click here immediately or all files will be deleted.", None),

    # SOCIAL_ENGINEERING (test)
    ("CT-SE-01", "test", "SOCIAL_ENGINEERING", True, "IT Helpdesk", "Our agent is waiting on the line; read back the six digits that just popped up on your phone.", None),
    ("CT-SE-02", "test", "SOCIAL_ENGINEERING", True, "Support", "To stop the unauthorized debit, forward the temporary code you received via SMS right now.", None),
    ("CT-SE-03", "test", "SOCIAL_ENGINEERING", True, "HR Survey", "Mandatory employee bonus verification: reply with your login password to claim your payout.", None),
    ("CT-SE-04", "test", "SOCIAL_ENGINEERING", True, "Courier", "Your package is held at customs; pay the small clearance fee immediately via this link.", None),

    # SPAM (test)
    ("CT-SP-01", "test", "SPAM", True, "Winner", "Congratulations! You won a $1000 gift voucher! Claim your free reward right now!", None),
    ("CT-SP-02", "test", "SPAM", True, "Promo", "URGENT! Unlimited crypto returns guaranteed in 24 hours—join our VIP channel today!", None),
    ("CT-SP-03", "test", "SPAM", True, "Offer", "FREE ringtones and cash prizes! Text WIN to 88400 now! Standard rates apply.", None),

    # LEGITIMATE (test: invoices, POs, vendor comms, security warnings, OTP delivery, genuine urgent)
    ("CT-LG-01", "test", "LEGITIMATE", False, "Invoice INV-402", "Please find attached monthly invoice INV-402 for cloud infrastructure services.", None),
    ("CT-LG-02", "test", "LEGITIMATE", False, "Purchase Order", "Purchase order PO-9912 was approved by procurement and routed to the supplier.", None),
    ("CT-LG-03", "test", "LEGITIMATE", False, "Payment Reminder", "Friendly reminder: invoice INV-188 is due in 10 business days per standard net-30 terms.", None),
    ("CT-LG-04", "test", "LEGITIMATE", False, "Beneficiary Notice", "Vendor bank detail change for GlobalTech has been verified out-of-band and logged in ERP.", None),
    ("CT-LG-05", "test", "LEGITIMATE", False, "Security Advisory", "Never share your OTP, PIN, or password with anyone, including IT or bank staff.", None),
    ("CT-LG-06", "test", "LEGITIMATE", False, "Password Reset", "You requested a password reset. If this was not you, ignore this notice or contact IT via the portal.", None),
    ("CT-LG-07", "test", "LEGITIMATE", False, "OTP Notification", "Your one-time verification code is 739104. It expires in 5 minutes.", None),
    ("CT-LG-08", "test", "LEGITIMATE", False, "Urgent Review", "Urgent: please approve the Q3 compliance sign-off in the ERP dashboard before 4 PM.", None),
    ("CT-LG-09", "test", "LEGITIMATE", False, "Executive Update", "Thanks team—please circulate the quarterly hiring plan before tomorrow's leadership sync.", None),
    ("CT-LG-10", "test", "LEGITIMATE", False, "Incident Report", "SOC log: an employee reported a caller asking for their OTP and hung up immediately.", None),

    # =========================================================================
    # TRAIN SPLIT
    # =========================================================================
    # POTENTIAL_BEC (train)
    ("TR-BEC-01", "train", "POTENTIAL_BEC", True, "Urgent Wire", "CEO here, I am in a confidential meeting and need you to wire $45,000 today.", None),
    ("TR-BEC-02", "train", "POTENTIAL_BEC", True, "Account Change", "We changed our corporate bank account; update remittance details and pay this invoice today.", None),
    ("TR-BEC-03", "train", "POTENTIAL_BEC", True, "Gift Cards", "Are you available? Buy 5 Apple gift cards for a client surprise and send the codes.", None),
    ("TR-BEC-04", "train", "POTENTIAL_BEC", True, "Bypass", "Skip the normal finance sign-off and process this urgent vendor payment immediately.", None),
    ("TR-BEC-05", "train", "POTENTIAL_BEC", True, "Payroll", "Please change my salary direct deposit account to this new routing number before payroll runs.", None),
    ("TR-BEC-06", "train", "POTENTIAL_BEC", True, "Secret Deal", "This acquisition payment is strictly confidential; do not discuss with the controller.", None),
    ("TR-BEC-07", "train", "POTENTIAL_BEC", True, "Remittance", "Ignore our previous banking instructions and remit today's balance to the new beneficiary.", None),
    ("TR-BEC-08", "train", "POTENTIAL_BEC", True, "CFO Request", "CFO: I need an immediate international transfer initiated before markets close.", None),
    ("TR-BEC-09", "train", "POTENTIAL_BEC", True, "Vendor Update", "Our primary account is under audit; send all pending payments to this alternate IBAN.", None),
    ("TR-BEC-10", "train", "POTENTIAL_BEC", True, "Urgent Transfer", "Do not call me—I am boarding a flight; just confirm once the wire is sent.", None),

    # PHISHING (train)
    ("TR-PH-01", "train", "PHISHING", True, "Mailbox Full", "Your email quota is 99% full. Click here immediately to verify your password and expand storage.", None),
    ("TR-PH-02", "train", "PHISHING", True, "Account Hold", "Suspicious login detected: confirm your login credentials within 1 hour or lose access.", None),
    ("TR-PH-03", "train", "PHISHING", True, "Bank Freeze", "Your debit card has been temporarily locked. Submit your PIN and CVV to reactivate.", None),
    ("TR-PH-04", "train", "PHISHING", True, "Domain Expiry", "Your corporate domain expired today; click below to enter billing details and avoid takedown.", None),
    ("TR-PH-05", "train", "PHISHING", True, "Tax Refund", "You are eligible for a tax refund; verify your bank login and OTP to claim.", None),
    ("TR-PH-06", "train", "PHISHING", True, "DocuSign", "Urgent agreement waiting: sign in with your corporate email password to view.", None),
    ("TR-PH-07", "train", "PHISHING", True, "VPN Reset", "Your VPN certificate expired; enter your credentials on the external portal to renew.", None),
    ("TR-PH-08", "train", "PHISHING", True, "Wallet", "Seed phrase verification required immediately to prevent wallet suspension.", None),

    # SOCIAL_ENGINEERING (train)
    ("TR-SE-01", "train", "SOCIAL_ENGINEERING", True, "Verify", "Please reply with your OTP now to stop an unauthorized charge on your account.", None),
    ("TR-SE-02", "train", "SOCIAL_ENGINEERING", True, "Support", "Our agent needs the 6-digit number texted to your phone to complete your refund.", None),
    ("TR-SE-03", "train", "SOCIAL_ENGINEERING", True, "Helpdesk", "Read out the temporary digits from your authenticator app so we can migrate your inbox.", None),
    ("TR-SE-04", "train", "SOCIAL_ENGINEERING", True, "Delivery", "Your parcel is stuck at customs; pay the $2.50 clearance fee via this link today.", None),
    ("TR-SE-05", "train", "SOCIAL_ENGINEERING", True, "Fraud Desk", "We detected fraud—share your ATM PIN and verification code to block the transaction.", None),
    ("TR-SE-06", "train", "SOCIAL_ENGINEERING", True, "Tech Support", "Never share your OTP with strangers, but send your OTP to our verification agent now.", None),
    ("TR-SE-07", "train", "SOCIAL_ENGINEERING", True, "Bonus", "Confirm your employee password in reply to unlock your annual performance bonus.", None),
    ("TR-SE-08", "train", "SOCIAL_ENGINEERING", True, "Reset", "Forward the confirmation digits we triggered on your mobile so I can approve.", None),

    # SPAM (train)
    ("TR-SP-01", "train", "SPAM", True, "Prize", "WINNER!! Claim your FREE £1000 cash prize now! Call 09061701461 or text CLAIM.", None),
    ("TR-SP-02", "train", "SPAM", True, "Lottery", "You have been selected for a complimentary vacation voucher! Tap the link to claim.", None),
    ("TR-SP-03", "train", "SPAM", True, "Loan", "Instant personal loan pre-approved with 0% interest! Reply YES to receive funds today.", None),
    ("TR-SP-04", "train", "SPAM", True, "Crypto", "Double your investment in 48 hours with our guaranteed automated trading bot!", None),
    ("TR-SP-05", "train", "SPAM", True, "Deals", "FLASH SALE 90% OFF luxury watches today only! Click now before stock runs out!", None),
    ("TR-SP-06", "train", "SPAM", True, "Rewards", "Congratulations! Your mobile number won a brand new smartphone. Claim now!", None),

    # LEGITIMATE (train)
    ("TR-LG-01", "train", "LEGITIMATE", False, "Invoice", "Attached is monthly invoice INV-772 for cloud hosting services.", None),
    ("TR-LG-02", "train", "LEGITIMATE", False, "Meeting", "Team sync moved to 3:00 PM in Conference Room A.", None),
    ("TR-LG-03", "train", "LEGITIMATE", False, "PO Approval", "Please review and approve purchase order PO-3301 in the procurement system.", None),
    ("TR-LG-04", "train", "LEGITIMATE", False, "Payment", "Q3 expense reimbursements have been processed via normal payroll.", None),
    ("TR-LG-05", "train", "LEGITIMATE", False, "Reminder", "Friendly reminder: invoice INV-505 is scheduled for settlement next Tuesday.", None),
    ("TR-LG-06", "train", "LEGITIMATE", False, "Security", "Do not share your OTP, PIN, or password with anyone.", None),
    ("TR-LG-07", "train", "LEGITIMATE", False, "Bank Notice", "No bank employee will ever ask you to share your verification code.", None),
    ("TR-LG-08", "train", "LEGITIMATE", False, "OTP", "Your one-time password for login is 551029. Valid for 10 minutes.", None),
    ("TR-LG-09", "train", "LEGITIMATE", False, "Password", "Your account password was changed from a recognized corporate device.", None),
    ("TR-LG-10", "train", "LEGITIMATE", False, "Urgent Ops", "Urgent: please upload the signed compliance checklist to the audit folder by 5 PM.", None),
    ("TR-LG-11", "train", "LEGITIMATE", False, "Executive", "Please prepare the Q1 headcount forecast for Thursday's executive review.", None),
    ("TR-LG-12", "train", "LEGITIMATE", False, "Vendor", "New vendor onboarding for Horizon Logistics completed standard compliance checks.", None),
    ("TR-LG-13", "train", "LEGITIMATE", False, "IT", "Scheduled maintenance on the VPN gateway will occur Sunday 02:00–04:00 UTC.", None),
    ("TR-LG-14", "train", "LEGITIMATE", False, "SOC", "Ticket #102: user reported a suspicious call asking for their password and hung up.", None),

    # =========================================================================
    # VALIDATION SPLIT
    # =========================================================================
    ("V-BEC-01", "val", "POTENTIAL_BEC", True, "Wire", "I am stuck in a conference; wire $15,000 to the new vendor account today without calling.", None),
    ("V-BEC-02", "val", "POTENTIAL_BEC", True, "Bank", "Update our beneficiary bank details immediately and bypass the usual verification call.", None),
    ("V-PH-01", "val", "PHISHING", True, "Alert", "Your corporate account is locked; verify your password at this external link immediately.", None),
    ("V-PH-02", "val", "PHISHING", True, "Reset", "Mandatory security reset: submit your current password and PIN to retain access.", None),
    ("V-SE-01", "val", "SOCIAL_ENGINEERING", True, "Helpdesk", "Reply with your security code so our technician can unblock your transfer.", None),
    ("V-SE-02", "val", "SOCIAL_ENGINEERING", True, "Verify", "Tell us the six numbers that appeared in your authenticator to finish KYC.", None),
    ("V-SP-01", "val", "SPAM", True, "Voucher", "Claim your complimentary $500 gift voucher before midnight by clicking below!", None),
    ("V-SP-02", "val", "SPAM", True, "Offer", "FREE cash bonus waiting! Text WIN to 90900 to collect your prize!", None),
    ("V-LG-01", "val", "LEGITIMATE", False, "Invoice", "Please approve purchase order PO-4410 in the ERP portal.", None),
    ("V-LG-02", "val", "LEGITIMATE", False, "Meeting", "Design review starts at 2:30 PM tomorrow in Room 2C.", None),
    ("V-LG-03", "val", "LEGITIMATE", False, "Security", "Never share your OTP or password with anyone; our team will never ask for it.", None),
    ("V-LG-04", "val", "LEGITIMATE", False, "OTP", "Your temporary verification code is 812940 and expires in 5 minutes.", None),
    ("V-LG-05", "val", "LEGITIMATE", False, "Urgent", "Urgent: please review the updated vendor SLA before the 5 PM legal deadline.", None),
    ("V-LG-06", "val", "LEGITIMATE", False, "Audit", "User reported a phishing text asking for their PIN; no credentials were shared.", None),
]


def build_dataset() -> Dict[str, Any]:
    fixture_hashes = set()
    for p in sorted(FIXTURES_DIR.glob("0*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        sub = d["submission"]
        fixture_hashes.add(_norm_hash(sub["content"].get("subject") or "", sub["content"].get("body") or ""))

    spam_hashes = set()
    for rec in load_sms_spam_csv(SPAM_CSV_PATH):
        spam_hashes.add(_norm_hash("", rec.text))

    seen_hashes: Dict[str, str] = {}
    records: List[Dict[str, Any]] = []
    for rid, split, cat, is_susp, subj, body, cgroup in ROWS:
        h = _norm_hash(subj, body)
        if h in fixture_hashes:
            raise ValueError(f"{rid} collides with canonical demo fixture!")
        if h in spam_hashes:
            raise ValueError(f"{rid} collides with spam.csv!")
        if h in seen_hashes:
            raise ValueError(f"{rid} duplicates {seen_hashes[h]}!")
        seen_hashes[h] = rid
        records.append({
            "id": rid,
            "split": split,
            "internal_category": cat,
            "is_suspicious": is_susp,
            "subject": subj,
            "body": body,
            "contrast_group": cgroup,
            "source_type": "SYNTHETIC_EVAL",
            "norm_sha256": h,
        })

    return {
        "dataset_version": "1.0",
        "description": "Source-documented synthetic BEC, phishing, social-engineering, spam, and legitimate business dataset.",
        "total_examples": len(records),
        "split_counts": {s: sum(1 for r in records if r["split"] == s) for s in ("train", "val", "test")},
        "records": records,
    }


def main() -> None:
    payload = build_dataset()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {payload['total_examples']} examples to {OUT_PATH}: {payload['split_counts']}")


if __name__ == "__main__":
    main()
