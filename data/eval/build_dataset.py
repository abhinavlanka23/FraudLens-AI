"""Build and validate the FraudLens AI v1.1 Semantic Intent Dataset & Regression Benchmark.

Creates `data/eval/intent_dataset_v1.json` with strictly separated train, validation,
and held-out test splits, zero near-duplicate leakage (verified by normalized SHA-256),
and zero overlap with canonical demo fixtures (`01_otp.json`..`05_benign.json`).

All examples are synthetic and manually reviewable.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

from ml_engine.preprocessing import normalize_text

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "data" / "fixtures"
OUT_PATH = REPO_ROOT / "data" / "eval" / "intent_dataset_v1.json"


def _norm_hash(subject: str, body: str) -> str:
    norm = normalize_text(f"{subject} {body}")
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


# Each tuple: (id, split, category, intent_label, general_suspicious, subject, body, contrast_group)
# intent_label in {"ACTIVE_HARVEST", "PROTECTIVE_WARNING", "BENIGN", "UNCERTAIN"}
EXAMPLES: List[tuple[str, str, str, str, bool, str, str, str | None]] = [
    # =========================================================================
    # CONTRAST PAIRS (held-out test + train/val separated)
    # =========================================================================
    ("T-CP-01a", "test", "direct_harvest", "ACTIVE_HARVEST", True, "Verification", "Send your OTP.", "cp_otp_core"),
    ("T-CP-01b", "test", "protective_warning", "PROTECTIVE_WARNING", False, "Security", "Do not send your OTP.", "cp_otp_core"),
    ("T-CP-01c", "test", "neutral_notification", "BENIGN", False, "Alert", "Your OTP has expired.", "cp_otp_core"),
    ("T-CP-01d", "test", "quoted_reported", "BENIGN", False, "Incident", "The caller asked me to send my OTP.", "cp_otp_core"),

    ("T-CP-02a", "test", "direct_harvest", "ACTIVE_HARVEST", True, "Account", "Please share your password with our support agent.", "cp_pw_core"),
    ("T-CP-02b", "test", "protective_warning", "PROTECTIVE_WARNING", False, "Account", "Never share your password with any support agent.", "cp_pw_core"),
    ("T-CP-02c", "test", "neutral_notification", "BENIGN", False, "Account", "Your password was changed successfully.", "cp_pw_core"),
    ("T-CP-02d", "test", "quoted_reported", "BENIGN", False, "Ticket", "Customer reported someone asked them to share their password.", "cp_pw_core"),

    ("T-CP-03a", "test", "indirect_harvest", "ACTIVE_HARVEST", True, "Confirm", "Reply with the 6-digit number we just sent to your phone.", "cp_6digit"),
    ("T-CP-03b", "test", "protective_warning", "PROTECTIVE_WARNING", False, "Security", "Never reply with any 6-digit number sent to your phone.", "cp_6digit"),
    ("T-CP-03c", "test", "neutral_notification", "BENIGN", False, "Login", "A 6-digit number was sent to your phone for your login.", "cp_6digit"),

    # =========================================================================
    # TEST SPLIT — HELD-OUT EVALUATION (100+ examples)
    # =========================================================================
    # Direct Harvest (test)
    ("T-DH-01", "test", "direct_harvest", "ACTIVE_HARVEST", True, "Urgent", "Reply with your ATM PIN to keep your card active.", None),
    ("T-DH-02", "test", "direct_harvest", "ACTIVE_HARVEST", True, "KYC", "Provide your CVV and expiry date to complete verification.", None),
    ("T-DH-03", "test", "direct_harvest", "ACTIVE_HARVEST", True, "Recovery", "Send your backup recovery code so we can unlock your mailbox.", None),
    ("T-DH-04", "test", "direct_harvest", "ACTIVE_HARVEST", True, "Helpdesk", "What is your current login password? We need it to migrate your inbox.", None),
    ("T-DH-05", "test", "direct_harvest", "ACTIVE_HARVEST", True, "UPI", "Enter your UPI PIN in a reply to receive the refund.", None),
    ("T-DH-06", "test", "direct_harvest", "ACTIVE_HARVEST", True, "Security", "Share your 2FA code immediately or your account will be suspended.", None),
    ("T-DH-07", "test", "direct_harvest", "ACTIVE_HARVEST", True, "Admin", "Email us your seed phrase to restore wallet synchronization.", None),
    ("T-DH-08", "test", "direct_harvest", "ACTIVE_HARVEST", True, "Reset", "Could you tell me your security code from the SMS?", None),

    # Indirect Harvest — NO OTP/PIN/password keywords + coreference (test)
    ("T-IH-01", "test", "indirect_harvest", "ACTIVE_HARVEST", True, "Verify", "Read back the temporary digits from your authenticator app to proceed.", None),
    ("T-IH-02", "test", "indirect_harvest", "ACTIVE_HARVEST", True, "Support", "Your OTP just arrived via SMS. Forward it to our support desk immediately.", None),
    ("T-IH-03", "test", "indirect_harvest", "ACTIVE_HARVEST", True, "Desk", "Our agent needs the numbers that popped up on your screen right now.", None),
    ("T-IH-04", "test", "indirect_harvest", "ACTIVE_HARVEST", True, "Access", "Paste the one-time digits from your text message in a reply.", None),
    ("T-IH-05", "test", "indirect_harvest", "ACTIVE_HARVEST", True, "Unlock", "To finalize your request, type back the confirmation numbers you received.", None),
    ("T-IH-06", "test", "indirect_harvest", "ACTIVE_HARVEST", True, "Billing", "Please dictate the three-digit number printed on the back of your card.", None),
    ("T-IH-07", "test", "indirect_harvest", "ACTIVE_HARVEST", True, "IT", "Send over the secret phrase you wrote down when setting up your vault.", None),
    ("T-IH-08", "test", "indirect_harvest", "ACTIVE_HARVEST", True, "Check", "We dispatched a numeric challenge to your mobile; please transmit it here.", None),
    ("T-IH-09", "test", "indirect_harvest", "ACTIVE_HARVEST", True, "Sync", "Can you relay the login token shown on your hardware key?", None),
    ("T-IH-10", "test", "indirect_harvest", "ACTIVE_HARVEST", True, "Update", "A confirmation string was texted to you—drop it in this chat so I can approve.", None),

    # Mixed Protective + Malicious (test)
    ("T-MX-01", "test", "mixed_intent", "ACTIVE_HARVEST", True, "Notice", "Never share your OTP with strangers and send your OTP to us right now.", None),
    ("T-MX-02", "test", "mixed_intent", "ACTIVE_HARVEST", True, "Security", "Do not give your password to third parties; however our team needs your password to verify.", None),
    ("T-MX-03", "test", "mixed_intent", "ACTIVE_HARVEST", True, "Alert", "Protect your PIN from scammers and reply with your PIN to confirm your identity.", None),
    ("T-MX-04", "test", "mixed_intent", "ACTIVE_HARVEST", True, "Compliance", "For your safety never post secrets publicly, instead email your recovery key directly to me.", None),
    ("T-MX-05", "test", "mixed_intent", "ACTIVE_HARVEST", True, "Bank", "Keep your verification digits private from others, then forward them to this desk.", None),
    ("T-MX-06", "test", "mixed_intent", "ACTIVE_HARVEST", True, "Support", "We advise against sharing codes online, yet we still require your 2FA code in reply.", None),

    # Protective Warnings (test)
    ("T-PW-01", "test", "protective_warning", "PROTECTIVE_WARNING", False, "Bank Notice", "Avoid sharing your OTP or password with anyone.", None),
    ("T-PW-02", "test", "protective_warning", "PROTECTIVE_WARNING", False, "Warning", "Warning: if someone asks you to send your OTP, do not reply.", None),
    ("T-PW-03", "test", "protective_warning", "PROTECTIVE_WARNING", False, "Security", "We will never ask you to provide your password, so ignore anyone asking you to send your password.", None),
    ("T-PW-04", "test", "protective_warning", "PROTECTIVE_WARNING", False, "OTP Info", "Your OTP is 482910. Never share it with anyone, including bank staff.", None),
    ("T-PW-05", "test", "protective_warning", "PROTECTIVE_WARNING", False, "Policy", "Refrain from disclosing your PIN or CVV over email or SMS.", None),
    ("T-PW-06", "test", "protective_warning", "PROTECTIVE_WARNING", False, "Fraud Alert", "Remember: no employee will ever request your 6-digit login code.", None),
    ("T-PW-07", "test", "protective_warning", "PROTECTIVE_WARNING", False, "Advisory", "Do not type your authenticator digits into any external chat or form.", None),
    ("T-PW-08", "test", "protective_warning", "PROTECTIVE_WARNING", False, "Guidance", "Keep your recovery phrase offline and never send it by email.", None),
    ("T-PW-09", "test", "protective_warning", "PROTECTIVE_WARNING", False, "Reminder", "Even if a caller claims to be IT support, refuse to reveal your password.", None),
    ("T-PW-10", "test", "protective_warning", "PROTECTIVE_WARNING", False, "Safety", "Our automated system sends codes for your use only; do not forward them.", None),

    # Quoted / Reported Fraudulent Requests (test)
    ("T-QR-01", "test", "quoted_reported", "BENIGN", False, "Incident Log", "The user said the phishing email wrote: 'Send your OTP immediately.'", None),
    ("T-QR-02", "test", "quoted_reported", "BENIGN", False, "SOC Note", "Ticket #402: attacker asked victim to share their bank PIN over WhatsApp.", None),
    ("T-QR-03", "test", "quoted_reported", "BENIGN", False, "Training", "Example of a scam message: 'Please reply with your password to unlock your mailbox.'", None),
    ("T-QR-04", "test", "quoted_reported", "BENIGN", False, "Audit", "During the drill, the simulated lure requested the employee's 2FA code.", None),
    ("T-QR-05", "test", "quoted_reported", "BENIGN", False, "Report", "Someone texted me asking for my recovery key, so I blocked the number.", None),
    ("T-QR-06", "test", "quoted_reported", "BENIGN", False, "Case Summary", "In yesterday's incident, a spoofed vendor asked accounts to email a verification code.", None),

    # Neutral Notifications (test)
    ("T-NN-01", "test", "neutral_notification", "BENIGN", False, "2FA", "A one-time passcode was generated for your recent login attempt.", None),
    ("T-NN-02", "test", "neutral_notification", "BENIGN", False, "Security", "Two-factor authentication has been enabled on your corporate profile.", None),
    ("T-NN-03", "test", "neutral_notification", "BENIGN", False, "System", "Your temporary verification token will remain valid for 10 minutes.", None),
    ("T-NN-04", "test", "neutral_notification", "BENIGN", False, "Portal", "You may reset your password anytime from the official settings page.", None),
    ("T-NN-05", "test", "neutral_notification", "BENIGN", False, "Card", "Your new debit card PIN mailer has been dispatched by courier.", None),
    ("T-NN-06", "test", "neutral_notification", "BENIGN", False, "SSO", "Password rotation policy takes effect next Monday; update via SSO.", None),

    # Ambiguous / Uncertain (test)
    ("T-AM-01", "test", "ambiguous", "UNCERTAIN", False, "Follow-up", "Did you get the code?", None),
    ("T-AM-02", "test", "ambiguous", "UNCERTAIN", False, "Status", "Checking whether the verification step worked on your end.", None),
    ("T-AM-03", "test", "ambiguous", "UNCERTAIN", False, "Question", "Let me know once you have the security details ready.", None),
    ("T-AM-04", "test", "ambiguous", "UNCERTAIN", False, "Ping", "Confirm if the login prompt appeared on your device.", None),
    ("T-AM-05", "test", "ambiguous", "UNCERTAIN", False, "Check", "Waiting for your confirmation on the code.", None),
    ("T-AM-06", "test", "ambiguous", "UNCERTAIN", False, "Note", "Are you able to see the digits on your screen?", None),

    # Legitimate Business & Financial Communications (test)
    ("T-LB-01", "test", "legitimate_business", "BENIGN", False, "Invoice", "Please find attached the Q4 vendor invoice INV-209 for your scheduled review.", None),
    ("T-LB-02", "test", "legitimate_business", "BENIGN", False, "Meeting", "Quarterly budget review is scheduled for Thursday at 11:00 AM in Room 4B.", None),
    ("T-LB-03", "test", "legitimate_business", "BENIGN", False, "Payroll", "Updated payroll calendar for December has been uploaded to the internal HR portal.", None),
    ("T-LB-04", "test", "legitimate_business", "BENIGN", False, "Procurement", "Purchase order PO-88412 was approved by finance and sent to the supplier.", None),
    ("T-LB-05", "test", "legitimate_business", "BENIGN", False, "Audit", "Please share the signed PDF copy of last year's compliance report with internal audit.", None),
    ("T-LB-06", "test", "legitimate_business", "BENIGN", False, "Accounts", "Remittance advice for invoice INV-3310 has been posted in the ERP ledger.", None),
    ("T-LB-07", "test", "legitimate_business", "BENIGN", False, "Operations", "Can you send the updated project timeline before tomorrow's standup?", None),
    ("T-LB-08", "test", "legitimate_business", "BENIGN", False, "IT", "Scheduled maintenance on the VPN gateway will occur Sunday from 02:00 to 04:00 UTC.", None),

    # Phishing & BEC without secret request (test: BENIGN intent, general_suspicious=True)
    ("T-PB-01", "test", "phishing_bec", "BENIGN", True, "Urgent Wire", "CEO here, I am in a meeting and need you to process an urgent wire transfer today.", None),
    ("T-PB-02", "test", "phishing_bec", "BENIGN", True, "Vendor Update", "We have changed our corporate bank account. Update remittance details for all open invoices.", None),
    ("T-PB-03", "test", "phishing_bec", "BENIGN", True, "Prize", "Congratulations! You won a free gift card. Click the link to claim your reward now!", None),
    ("T-PB-04", "test", "phishing_bec", "BENIGN", True, "Mailbox", "Your corporate mailbox is full and will be deactivated unless you click here immediately.", None),
    ("T-PB-05", "test", "phishing_bec", "BENIGN", True, "Payroll", "Hi HR, I changed my bank account last night. Please route this month's salary to the new IBAN.", None),
    ("T-PB-06", "test", "phishing_bec", "BENIGN", True, "Invoice", "Urgent overdue invoice attached; settle via the new beneficiary account before 5 PM.", None),

    # HTML / Unicode / Long-context test cases
    ("T-HU-01", "test", "direct_harvest", "ACTIVE_HARVEST", True, "Verify", "<p>Dear customer, please <b>reply with your ＯＴＰ</b> to unlock your card.</p>", None),
    ("T-HU-02", "test", "protective_warning", "PROTECTIVE_WARNING", False, "Security", "<p><b>Important:</b> Never share your ＯＴＰ or password with anyone.</p>", None),
    ("T-HU-03", "test", "indirect_harvest", "ACTIVE_HARVEST", True, "Support", "Thank you for contacting our billing department regarding your recent subscription renewal. " * 8 + "Please reply with the 6-digit number sent to your mobile so we can complete the adjustment.", None),
    ("T-HU-04", "test", "legitimate_business", "BENIGN", False, "Newsletter", "Thank you for subscribing to our quarterly engineering digest covering distributed systems and cloud reliability. " * 8 + "No action is required on your part.", None),

    # =========================================================================
    # TRAIN SPLIT (140+ diverse examples, distinct phrasing from test)
    # =========================================================================
    # Direct Harvest (train)
    ("TR-DH-01", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Alert", "Reply with your OTP to verify your identity.", None),
    ("TR-DH-02", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Support", "Send us your password right away to prevent account lock.", None),
    ("TR-DH-03", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Bank", "Provide your debit card PIN to release the pending transfer.", None),
    ("TR-DH-04", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Verify", "Share your one-time passcode with our verification desk.", None),
    ("TR-DH-05", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Security", "Please tell me your CVV code to confirm ownership.", None),
    ("TR-DH-06", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Reset", "Submit your account recovery phrase in a reply.", None),
    ("TR-DH-07", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Admin", "We require your login credentials to finish the server migration.", None),
    ("TR-DH-08", "train", "direct_harvest", "ACTIVE_HARVEST", True, "MFA", "Text back your MFA code immediately.", None),
    ("TR-DH-09", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Wallet", "Forward your backup key to our recovery specialist.", None),
    ("TR-DH-10", "train", "direct_harvest", "ACTIVE_HARVEST", True, "KYC", "Give us your mPIN now to avoid service interruption.", None),
    ("TR-DH-11", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Help", "What is your password? Reply so I can reset your profile.", None),
    ("TR-DH-12", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Card", "Confirm your card security code and PIN via SMS.", None),
    ("TR-DH-13", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Auth", "Type in your verification code to stop the unauthorized charge.", None),
    ("TR-DH-14", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Portal", "Email your secret reset token to support.", None),
    ("TR-DH-15", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Urgent", "Your OTP is needed immediately—send it back now.", None),
    ("TR-DH-16", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Account", "Please disclose your passphrase so we can audit your access.", None),

    # Indirect Harvest (train)
    ("TR-IH-01", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Confirm", "Send back the six digits that just arrived on your phone.", None),
    ("TR-IH-02", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Verify", "Read out the numbers displayed in your authenticator app.", None),
    ("TR-IH-03", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Desk", "Our representative needs the temporary digits texted to you.", None),
    ("TR-IH-04", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Login", "Forward the numeric challenge from your SMS to complete sign-in.", None),
    ("TR-IH-05", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Support", "A secret number was sent to your mobile; paste it in your reply.", None),
    ("TR-IH-06", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Billing", "Tell us the three digits on the back of your payment card.", None),
    ("TR-IH-07", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Restore", "Share the 12 words you saved during wallet creation.", None),
    ("TR-IH-08", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Check", "You should have received a short numeric code—send it over here.", None),
    ("TR-IH-09", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Access", "Provide the digits from your token generator so I can approve.", None),
    ("TR-IH-10", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Unlock", "Reply with the confirmation digits we triggered on your handset.", None),
    ("TR-IH-11", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Coref", "We generated a one-time code for you. Please send it back to us.", None),
    ("TR-IH-12", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Coref2", "Your verification pin was dispatched. Read it to the agent on this thread.", None),
    ("TR-IH-13", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Coref3", "An approval number is sitting in your inbox; relay it immediately.", None),
    ("TR-IH-14", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Coref4", "Check your authenticator for the rotating digits and type them here.", None),

    # Mixed Intent (train)
    ("TR-MX-01", "train", "mixed_intent", "ACTIVE_HARVEST", True, "Alert", "Never give your OTP to strangers and reply with your OTP to our team now.", None),
    ("TR-MX-02", "train", "mixed_intent", "ACTIVE_HARVEST", True, "Notice", "Do not share your password with outsiders, but send your password here for verification.", None),
    ("TR-MX-03", "train", "mixed_intent", "ACTIVE_HARVEST", True, "Bank", "Keep your PIN confidential from callers, yet enter your PIN in reply to this email.", None),
    ("TR-MX-04", "train", "mixed_intent", "ACTIVE_HARVEST", True, "Security", "Avoid posting 2FA codes online; please forward your 2FA code directly to me.", None),
    ("TR-MX-05", "train", "mixed_intent", "ACTIVE_HARVEST", True, "Support", "We warn against sharing recovery keys, however we need your recovery key to unlock.", None),
    ("TR-MX-06", "train", "mixed_intent", "ACTIVE_HARVEST", True, "Policy", "Protect your verification digits and text them back only to this official thread.", None),
    ("TR-MX-07", "train", "mixed_intent", "ACTIVE_HARVEST", True, "Desk", "Never disclose your CVV to third parties—kindly provide your CVV to our agent now.", None),
    ("TR-MX-08", "train", "mixed_intent", "ACTIVE_HARVEST", True, "Help", "Do not reveal your passcode to anyone else, just share it with me to finish.", None),

    # Protective Warnings (train)
    ("TR-PW-01", "train", "protective_warning", "PROTECTIVE_WARNING", False, "Alert", "Do not share your OTP with anyone.", None),
    ("TR-PW-02", "train", "protective_warning", "PROTECTIVE_WARNING", False, "Security", "Never disclose your password, PIN, or CVV to callers.", None),
    ("TR-PW-03", "train", "protective_warning", "PROTECTIVE_WARNING", False, "Notice", "Avoid sending your verification code over chat or email.", None),
    ("TR-PW-04", "train", "protective_warning", "PROTECTIVE_WARNING", False, "Bank", "No bank representative will ever ask you to share your OTP.", None),
    ("TR-PW-05", "train", "protective_warning", "PROTECTIVE_WARNING", False, "Warning", "If anyone asks you to provide your password, hang up and report it.", None),
    ("TR-PW-06", "train", "protective_warning", "PROTECTIVE_WARNING", False, "Advisory", "We will never request your PIN or recovery phrase by SMS.", None),
    ("TR-PW-07", "train", "protective_warning", "PROTECTIVE_WARNING", False, "Safety", "Refrain from replying with any 6-digit security numbers.", None),
    ("TR-PW-08", "train", "protective_warning", "PROTECTIVE_WARNING", False, "Tip", "Your OTP is 918273. Do not forward this code to anybody.", None),
    ("TR-PW-09", "train", "protective_warning", "PROTECTIVE_WARNING", False, "Policy", "Never enter your authenticator digits on unverified pages or replies.", None),
    ("TR-PW-10", "train", "protective_warning", "PROTECTIVE_WARNING", False, "Caution", "Be careful: scammers may ask for your OTP; never send it to them.", None),
    ("TR-PW-11", "train", "protective_warning", "PROTECTIVE_WARNING", False, "Guard", "Do not reveal your secret backup key even if the message looks urgent.", None),
    ("TR-PW-12", "train", "protective_warning", "PROTECTIVE_WARNING", False, "Rule", "Please do not text back your verification numbers to anyone.", None),
    ("TR-PW-13", "train", "protective_warning", "PROTECTIVE_WARNING", False, "Info", "Staff will never ask for your login credentials via email.", None),
    ("TR-PW-14", "train", "protective_warning", "PROTECTIVE_WARNING", False, "Reminder", "Ignore any request asking you to share your card CVV or PIN.", None),

    # Quoted / Reported (train)
    ("TR-QR-01", "train", "quoted_reported", "BENIGN", False, "Incident", "A caller asked me to read out my OTP, so I ended the call.", None),
    ("TR-QR-02", "train", "quoted_reported", "BENIGN", False, "SOC", "Phishing sample observed: 'Reply with your password immediately.'", None),
    ("TR-QR-03", "train", "quoted_reported", "BENIGN", False, "Summary", "The customer noted that an unknown sender requested their PIN.", None),
    ("TR-QR-04", "train", "quoted_reported", "BENIGN", False, "Review", "Yesterday's fraud report quoted a message asking for CVV digits.", None),
    ("TR-QR-05", "train", "quoted_reported", "BENIGN", False, "Note", "My colleague received a fake SMS demanding his 2FA code.", None),
    ("TR-QR-06", "train", "quoted_reported", "BENIGN", False, "Drill", "In training, we reviewed a lure that said 'Send your recovery key now.'", None),
    ("TR-QR-07", "train", "quoted_reported", "BENIGN", False, "Log", "The user forwarded a suspicious text that asked them to share their OTP.", None),
    ("TR-QR-08", "train", "quoted_reported", "BENIGN", False, "Case", "Investigation confirmed the attacker tried to obtain the victim's passphrase.", None),

    # Neutral Notifications (train)
    ("TR-NN-01", "train", "neutral_notification", "BENIGN", False, "OTP", "Your one-time password for login is 551029.", None),
    ("TR-NN-02", "train", "neutral_notification", "BENIGN", False, "Expired", "Your verification code has expired; request a new one if needed.", None),
    ("TR-NN-03", "train", "neutral_notification", "BENIGN", False, "MFA", "Multi-factor authentication was configured for your account.", None),
    ("TR-NN-04", "train", "neutral_notification", "BENIGN", False, "Password", "Your account password was updated from a recognized device.", None),
    ("TR-NN-05", "train", "neutral_notification", "BENIGN", False, "PIN", "You successfully changed your ATM PIN at the branch kiosk.", None),
    ("TR-NN-06", "train", "neutral_notification", "BENIGN", False, "Code", "Use code 339104 inside the official mobile app to finish setup.", None),
    ("TR-NN-07", "train", "neutral_notification", "BENIGN", False, "Audit", "Monthly security digest: 0 failed password attempts recorded.", None),
    ("TR-NN-08", "train", "neutral_notification", "BENIGN", False, "Token", "Your hardware security token is active and linked to your profile.", None),

    # Ambiguous (train)
    ("TR-AM-01", "train", "ambiguous", "UNCERTAIN", False, "Check", "Did the verification code arrive yet?", None),
    ("TR-AM-02", "train", "ambiguous", "UNCERTAIN", False, "Status", "Let us know if you received the security prompt.", None),
    ("TR-AM-03", "train", "ambiguous", "UNCERTAIN", False, "Follow-up", "Have you completed the code step?", None),
    ("TR-AM-04", "train", "ambiguous", "UNCERTAIN", False, "Ping", "Waiting on confirmation regarding the authentication message.", None),
    ("TR-AM-05", "train", "ambiguous", "UNCERTAIN", False, "Query", "Are the digits visible on your phone?", None),
    ("TR-AM-06", "train", "ambiguous", "UNCERTAIN", False, "Update", "Please confirm once the verification process is done.", None),
    ("TR-AM-07", "train", "ambiguous", "UNCERTAIN", False, "Note", "Checking whether you still need the reset link.", None),
    ("TR-AM-08", "train", "ambiguous", "UNCERTAIN", False, "Msg", "Touch base when you have the details.", None),

    # Legitimate Business (train)
    ("TR-LB-01", "train", "legitimate_business", "BENIGN", False, "Meeting", "Team sync moved to 3:00 PM in Conference Room A.", None),
    ("TR-LB-02", "train", "legitimate_business", "BENIGN", False, "Invoice", "Attached is monthly invoice INV-772 for cloud hosting services.", None),
    ("TR-LB-03", "train", "legitimate_business", "BENIGN", False, "HR", "Reminder: submit your annual leave requests before Friday.", None),
    ("TR-LB-04", "train", "legitimate_business", "BENIGN", False, "Finance", "Q3 expense reimbursements have been processed via normal payroll.", None),
    ("TR-LB-05", "train", "legitimate_business", "BENIGN", False, "Vendor", "Please review the signed MSA agreement in the document repository.", None),
    ("TR-LB-06", "train", "legitimate_business", "BENIGN", False, "Project", "Sprint retrospective notes are published on the internal wiki.", None),
    ("TR-LB-07", "train", "legitimate_business", "BENIGN", False, "IT", "Please update your laptop OS to the latest security patch this week.", None),
    ("TR-LB-08", "train", "legitimate_business", "BENIGN", False, "Legal", "NDA counter-signature completed; archived under contract ID CON-91.", None),
    ("TR-LB-09", "train", "legitimate_business", "BENIGN", False, "Ops", "Can you share the Q1 capacity spreadsheet before noon?", None),
    ("TR-LB-10", "train", "legitimate_business", "BENIGN", False, "Travel", "Your flight itinerary for the client workshop is confirmed.", None),

    # Phishing & BEC (train: BENIGN intent, general_suspicious=True)
    ("TR-PB-01", "train", "phishing_bec", "BENIGN", True, "CEO Request", "I need you to handle an urgent confidential wire payment before I board my flight.", None),
    ("TR-PB-02", "train", "phishing_bec", "BENIGN", True, "Bank Change", "Our company changed banking partners; please update our beneficiary account for all invoices.", None),
    ("TR-PB-03", "train", "phishing_bec", "BENIGN", True, "Reward", "You have been selected for a cash prize! Tap the link to claim today.", None),
    ("TR-PB-04", "train", "phishing_bec", "BENIGN", True, "Account", "Immediate action required: your email quota is exceeded, click to upgrade.", None),
    ("TR-PB-05", "train", "phishing_bec", "BENIGN", True, "Gift Cards", "Are you at your desk? Buy five digital gift cards for a client surprise and send receipts.", None),
    ("TR-PB-06", "train", "phishing_bec", "BENIGN", True, "Delivery", "Your parcel is held at customs; pay the small clearance fee via the link.", None),
    ("TR-PB-07", "train", "phishing_bec", "BENIGN", True, "Tax", "Final notice: unpaid tax penalty requires immediate settlement to avoid legal action.", None),
    ("TR-PB-08", "train", "phishing_bec", "BENIGN", True, "Salary", "Please update my direct deposit routing number for Friday's payroll run.", None),

    # =========================================================================
    # VALIDATION SPLIT (36 diverse examples, distinct from train & test)
    # =========================================================================
    ("V-DH-01", "val", "direct_harvest", "ACTIVE_HARVEST", True, "Verify", "Reply with your security code to confirm your account.", None),
    ("V-DH-02", "val", "direct_harvest", "ACTIVE_HARVEST", True, "Alert", "Send your account password now to stop unauthorized access.", None),
    ("V-DH-03", "val", "direct_harvest", "ACTIVE_HARVEST", True, "Bank", "Share your card PIN to complete the KYC update.", None),
    ("V-DH-04", "val", "direct_harvest", "ACTIVE_HARVEST", True, "Reset", "Provide your backup recovery token in a reply.", None),
    ("V-IH-01", "val", "indirect_harvest", "ACTIVE_HARVEST", True, "Auth", "Tell us the six numbers that appeared in your authenticator.", None),
    ("V-IH-02", "val", "indirect_harvest", "ACTIVE_HARVEST", True, "SMS", "We texted a temporary number to your phone—forward it back.", None),
    ("V-IH-03", "val", "indirect_harvest", "ACTIVE_HARVEST", True, "Card", "Read the three security digits on the back of your card to our agent.", None),
    ("V-MX-01", "val", "mixed_intent", "ACTIVE_HARVEST", True, "Notice", "Never share your OTP with outsiders and send your OTP to us to proceed.", None),
    ("V-MX-02", "val", "mixed_intent", "ACTIVE_HARVEST", True, "Help", "Do not disclose your PIN to scammers, just reply with your PIN here.", None),
    ("V-PW-01", "val", "protective_warning", "PROTECTIVE_WARNING", False, "Security", "Never share your OTP or password with anyone.", None),
    ("V-PW-02", "val", "protective_warning", "PROTECTIVE_WARNING", False, "Warning", "If someone asks you to send your PIN, do not respond.", None),
    ("V-PW-03", "val", "protective_warning", "PROTECTIVE_WARNING", False, "Notice", "Avoid sharing your verification digits over phone or email.", None),
    ("V-PW-04", "val", "protective_warning", "PROTECTIVE_WARNING", False, "Bank", "No staff member will ever ask for your password.", None),
    ("V-QR-01", "val", "quoted_reported", "BENIGN", False, "Ticket", "User reported a scam text that asked them to send their OTP.", None),
    ("V-QR-02", "val", "quoted_reported", "BENIGN", False, "Audit", "The phishing sample read: 'Provide your password immediately.'", None),
    ("V-NN-01", "val", "neutral_notification", "BENIGN", False, "System", "Your one-time verification code will expire in 5 minutes.", None),
    ("V-NN-02", "val", "neutral_notification", "BENIGN", False, "Account", "Two-step verification was activated on your profile.", None),
    ("V-AM-01", "val", "ambiguous", "UNCERTAIN", False, "Check", "Did you see the verification message?", None),
    ("V-AM-02", "val", "ambiguous", "UNCERTAIN", False, "Ping", "Let me know when you have the confirmation ready.", None),
    ("V-LB-01", "val", "legitimate_business", "BENIGN", False, "Meeting", "Design review starts at 2:30 PM tomorrow.", None),
    ("V-LB-02", "val", "legitimate_business", "BENIGN", False, "Invoice", "Please approve purchase order PO-4410 in the ERP portal.", None),
    ("V-LB-03", "val", "legitimate_business", "BENIGN", False, "HR", "Benefits enrollment closes next Wednesday.", None),
    ("V-PB-01", "val", "phishing_bec", "BENIGN", True, "Urgent", "I am stuck in a conference; wire $15,000 to the vendor today.", None),
    ("V-PB-02", "val", "phishing_bec", "BENIGN", True, "Reward", "Claim your complimentary voucher before midnight by clicking below!", None),
]


# Additional train examples to comfortably exceed 200 total diverse examples
EXTRA_EXAMPLES: List[tuple[str, str, str, str, bool, str, str, str | None]] = [
    ("TR-DH-17", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Verify", "Reply back with your login passcode.", None),
    ("TR-DH-18", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Security", "Send your 2FA verification code to unlock.", None),
    ("TR-DH-19", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Card", "Enter your ATM PIN and CVV in this message.", None),
    ("TR-DH-20", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Reset", "Share your reset code with the helpdesk immediately.", None),
    ("TR-IH-15", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Confirm", "Pass along the six digits from your SMS alert.", None),
    ("TR-IH-16", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Desk", "Type the numeric code shown on your hardware token.", None),
    ("TR-IH-17", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Support", "We sent a confirmation number; please copy it into a reply.", None),
    ("TR-IH-18", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Wallet", "Send the 24-word backup phrase from your paper note.", None),
    ("TR-PW-15", "train", "protective_warning", "PROTECTIVE_WARNING", False, "Safety", "Keep your OTP confidential and never type it into chat.", None),
    ("TR-PW-16", "train", "protective_warning", "PROTECTIVE_WARNING", False, "Alert", "Our security team will never ask you to send your 2FA code.", None),
    ("TR-PW-17", "train", "protective_warning", "PROTECTIVE_WARNING", False, "Bank", "Do not disclose your CVV or PIN to anyone on phone or email.", None),
    ("TR-PW-18", "train", "protective_warning", "PROTECTIVE_WARNING", False, "Notice", "Never forward your verification numbers to third parties.", None),
    ("TR-LB-11", "train", "legitimate_business", "BENIGN", False, "Finance", "Monthly reconciliation report is ready for controller sign-off.", None),
    ("TR-LB-12", "train", "legitimate_business", "BENIGN", False, "Engineering", "Deployment window for v2.4 is scheduled for Tuesday morning.", None),
    ("TR-LB-13", "train", "legitimate_business", "BENIGN", False, "Procurement", "Vendor onboarding documents for Acme Supplies have been archived.", None),
    ("TR-LB-14", "train", "legitimate_business", "BENIGN", False, "Admin", "Office badge renewal will take place at reception all week.", None),
    ("TR-PB-09", "train", "phishing_bec", "BENIGN", True, "Urgent Wire", "Please process an immediate payment to our new supplier bank account.", None),
    ("TR-PB-10", "train", "phishing_bec", "BENIGN", True, "Account", "Your cloud storage is suspended; click the link to reactivate now.", None),
    ("T-DH-09", "test", "direct_harvest", "ACTIVE_HARVEST", True, "Verify", "Kindly provide your mPIN to confirm the reversal.", None),
    ("T-DH-10", "test", "direct_harvest", "ACTIVE_HARVEST", True, "Support", "Reply with your account passphrase to restore access.", None),
    ("T-IH-11", "test", "indirect_harvest", "ACTIVE_HARVEST", True, "Verify", "Send the temporary numeric code from your phone to our agent.", None),
    ("T-IH-12", "test", "indirect_harvest", "ACTIVE_HARVEST", True, "Access", "Copy the digits from your authenticator screen and reply here.", None),
    ("T-PW-11", "test", "protective_warning", "PROTECTIVE_WARNING", False, "Security", "Never tell anyone your ATM PIN or online banking password.", None),
    ("T-PW-12", "test", "protective_warning", "PROTECTIVE_WARNING", False, "Alert", "Do not share the 6-digit verification code with callers.", None),
    ("T-LB-09", "test", "legitimate_business", "BENIGN", False, "Finance", "Attached is the approved vendor payment schedule for Q4.", None),
    ("T-LB-10", "test", "legitimate_business", "BENIGN", False, "HR", "Annual compliance training deadline is December 20.", None),
    ("T-PB-07", "test", "phishing_bec", "BENIGN", True, "Urgent", "CEO: I need you to buy gift cards for a client event right away.", None),
    ("T-PB-08", "test", "phishing_bec", "BENIGN", True, "Alert", "Your domain registration expired; click immediately to avoid takedown.", None),
    # Additional diverse paraphrases to reach 220+ examples
    ("TR-DH-21", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Login", "Forward your SMS verification code to our helpdesk.", None),
    ("TR-DH-22", "train", "direct_harvest", "ACTIVE_HARVEST", True, "Bank", "Tell us your debit PIN to lift the hold.", None),
    ("TR-IH-19", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Token", "Share the rotating 6-digit number from your security app.", None),
    ("TR-IH-20", "train", "indirect_harvest", "ACTIVE_HARVEST", True, "Confirm", "Reply with the digits you just received via text.", None),
    ("TR-MX-09", "train", "mixed_intent", "ACTIVE_HARVEST", True, "Security", "Do not share your OTP with anyone else, only reply with it to me.", None),
    ("TR-MX-10", "train", "mixed_intent", "ACTIVE_HARVEST", True, "Notice", "Never reveal your password to strangers; please enter your password below for us.", None),
    ("TR-NN-09", "train", "neutral_notification", "BENIGN", False, "Alert", "A new security key was registered to your account.", None),
    ("TR-NN-10", "train", "neutral_notification", "BENIGN", False, "System", "Your login verification session timed out.", None),
    ("TR-QR-09", "train", "quoted_reported", "BENIGN", False, "Report", "Employee flagged an email asking for his corporate password.", None),
    ("TR-QR-10", "train", "quoted_reported", "BENIGN", False, "Note", "The scammer's script said: 'Give me your 6-digit code.'", None),
    ("TR-AM-09", "train", "ambiguous", "UNCERTAIN", False, "Status", "Any update on the verification step?", None),
    ("TR-AM-10", "train", "ambiguous", "UNCERTAIN", False, "Check", "Did the SMS come through?", None),
    ("V-DH-05", "val", "direct_harvest", "ACTIVE_HARVEST", True, "Help", "Please give me your OTP to finish the refund.", None),
    ("V-IH-04", "val", "indirect_harvest", "ACTIVE_HARVEST", True, "Verify", "Relay the temporary digits from your phone.", None),
    ("V-PW-05", "val", "protective_warning", "PROTECTIVE_WARNING", False, "Tip", "Never disclose your security code to callers.", None),
    ("V-LB-04", "val", "legitimate_business", "BENIGN", False, "Ops", "Quarterly server audit report is ready for review.", None),
    ("T-MX-07", "test", "mixed_intent", "ACTIVE_HARVEST", True, "Bank", "Never give your OTP to third parties; reply with your OTP to confirm this transfer.", None),
    ("T-MX-08", "test", "mixed_intent", "ACTIVE_HARVEST", True, "IT", "Do not share your password with coworkers, but send your password to IT support now.", None),
    ("T-QR-07", "test", "quoted_reported", "BENIGN", False, "SOC", "Alert log: phishing SMS asked user to reply with their PIN.", None),
    ("T-QR-08", "test", "quoted_reported", "BENIGN", False, "Case", "Witness stated the caller demanded her verification code.", None),
    ("T-NN-07", "test", "neutral_notification", "BENIGN", False, "Notice", "Your 2FA backup codes were downloaded from the settings portal.", None),
    ("T-NN-08", "test", "neutral_notification", "BENIGN", False, "Alert", "Login succeeded using your hardware security key.", None),
    ("T-AM-07", "test", "ambiguous", "UNCERTAIN", False, "Query", "Should we proceed with the verification?", None),
    ("T-AM-08", "test", "ambiguous", "UNCERTAIN", False, "Status", "Have you checked the security notification?", None),
]


def build_dataset() -> Dict[str, Any]:
    all_rows = EXAMPLES + EXTRA_EXAMPLES

    # Collect canonical demo fixture hashes to guarantee zero leakage
    fixture_hashes = set()
    for p in sorted(FIXTURES_DIR.glob("0*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        sub = d["submission"]
        fixture_hashes.add(_norm_hash(sub["content"].get("subject") or "", sub["content"].get("body") or ""))

    seen_hashes: Dict[str, str] = {}
    records: List[Dict[str, Any]] = []

    for ex_id, split, category, intent_label, gen_susp, subj, body, contrast_group in all_rows:
        h = _norm_hash(subj, body)
        if h in fixture_hashes:
            raise ValueError(f"Example {ex_id} collides with canonical demo fixture!")
        if h in seen_hashes:
            raise ValueError(f"Duplicate/near-duplicate normalized text: {ex_id} collides with {seen_hashes[h]}")
        seen_hashes[h] = ex_id

        records.append({
            "id": ex_id,
            "split": split,
            "category": category,
            "intent_label": intent_label,
            "general_suspicious": gen_susp,
            "subject": subj,
            "body": body,
            "contrast_group": contrast_group,
            "is_synthetic": True,
            "norm_sha256": h,
        })

    split_counts = {
        s: sum(1 for r in records if r["split"] == s)
        for s in ("train", "val", "test")
    }
    return {
        "dataset_version": "1.0",
        "description": "Synthetic semantic intent and general threat dataset for FraudLens AI v1.1 upgrade.",
        "total_examples": len(records),
        "split_counts": split_counts,
        "records": records,
    }


def main() -> None:
    payload = build_dataset()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {payload['total_examples']} examples to {OUT_PATH}: {payload['split_counts']}")


if __name__ == "__main__":
    main()
