import React, { useEffect, useState } from 'react';
import {
  SUPPORTED_CURRENCIES,
  decimalStringToMinorUnits,
  minorUnitsToDecimalString,
} from '../utils/currency';

const CHANNELS = [
  { value: 'email', label: 'Email' },
  { value: 'sms', label: 'SMS' },
  { value: 'url', label: 'URL' },
  { value: 'payment_request', label: 'Payment Request' },
  { value: 'mixed', label: 'Mixed' },
];

const TRISTATE_OPTIONS = [
  { value: 'unknown', label: 'Unknown' },
  { value: 'yes', label: 'Yes' },
  { value: 'no', label: 'No' },
];

export function createInitialFormState() {
  return {
    submissionId: '',
    isDemo: false,
    channel: 'email',
    subject: '',
    body: '',
    urlsText: '',
    rawHeaders: '',
    senderId: '',
    displayName: '',
    emailAddress: '',
    phoneNumber: '',
    claimedOrganization: '',
    knownSender: 'unknown',
    userInitiatedContact: 'unknown',
    expectedCommunication: 'unknown',
    claimedTransactionId: '',
    vendorId: '',
    invoiceId: '',
    beneficiaryId: '',
    amountDecimal: '',
    currency: '',
  };
}

export function submissionToFormState(sub) {
  const ctx = sub.context || {};
  const snd = sub.sender || {};
  const cnt = sub.content || {};
  return {
    submissionId: sub.submission_id || '',
    isDemo: Boolean(sub.provenance?.is_synthetic_demo),
    channel: sub.channel || 'email',
    subject: cnt.subject || '',
    body: cnt.body || '',
    urlsText: (cnt.urls || []).join('\n'),
    rawHeaders: cnt.raw_headers || '',
    senderId: snd.sender_id || '',
    displayName: snd.display_name || '',
    emailAddress: snd.email_address || '',
    phoneNumber: snd.phone_number || '',
    claimedOrganization: snd.claimed_organization || '',
    knownSender: snd.known_sender || 'unknown',
    userInitiatedContact: ctx.user_initiated_contact || 'unknown',
    expectedCommunication: ctx.expected_communication || 'unknown',
    claimedTransactionId: ctx.claimed_transaction_id || '',
    vendorId: ctx.vendor_id || '',
    invoiceId: ctx.invoice_id || '',
    beneficiaryId: ctx.beneficiary_id || '',
    amountDecimal:
      ctx.amount_minor !== null && ctx.amount_minor !== undefined
        ? minorUnitsToDecimalString(ctx.amount_minor, ctx.currency || 'INR')
        : '',
    currency: ctx.currency || '',
  };
}

function generateSubmissionId() {
  const rand = Math.random().toString(36).slice(2, 8).toUpperCase();
  return `SUB-${Date.now().toString(36).toUpperCase()}-${rand}`;
}

export default function SubmissionForm({
  formState,
  onChange,
  onSubmit,
  onReset,
  loading,
  serverErrors,
}) {
  const [showHeaders, setShowHeaders] = useState(false);
  const [showSender, setShowSender] = useState(false);
  const [showFinancial, setShowFinancial] = useState(false);
  const [localErrors, setLocalErrors] = useState([]);

  useEffect(() => {
    if (formState.rawHeaders) setShowHeaders(true);
    if (
      formState.senderId ||
      formState.displayName ||
      formState.emailAddress ||
      formState.phoneNumber ||
      formState.claimedOrganization
    ) {
      setShowSender(true);
    }
    if (
      formState.channel === 'payment_request' ||
      formState.vendorId ||
      formState.invoiceId ||
      formState.beneficiaryId ||
      formState.amountDecimal ||
      formState.claimedTransactionId
    ) {
      setShowFinancial(true);
    }
  }, [formState.submissionId, formState.channel]);

  const updateField = (field, value) => {
    setLocalErrors([]);
    onChange({
      ...formState,
      isDemo: false,
      submissionId: formState.isDemo ? '' : formState.submissionId,
      [field]: value,
    });
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    const errs = [];

    const urls = formState.urlsText
      .split(/[\n,]+/)
      .map((u) => u.trim())
      .filter(Boolean);

    if (['sms', 'email', 'mixed'].includes(formState.channel) && !formState.body.trim()) {
      errs.push('Message body is required for SMS, Email, and Mixed channels.');
    }
    if (formState.channel === 'url' && urls.length === 0) {
      errs.push('At least one URL is required when the channel is URL.');
    }

    const hasAmount = Boolean(formState.amountDecimal.trim());
    const hasCurrency = Boolean(formState.currency.trim());
    if (hasAmount !== hasCurrency) {
      errs.push('Amount and Currency must both be provided together, or both left blank.');
    }

    let amountMinor = null;
    let currency = null;
    if (hasAmount && hasCurrency) {
      const conv = decimalStringToMinorUnits(formState.amountDecimal, formState.currency);
      if (!conv.ok) {
        errs.push(conv.error);
      } else {
        amountMinor = conv.amountMinor;
        currency = formState.currency;
      }
    }

    if (errs.length > 0) {
      setLocalErrors(errs);
      return;
    }

    const payload = {
      contract_version: '1.1',
      submission_id: formState.isDemo && formState.submissionId ? formState.submissionId : generateSubmissionId(),
      submitted_at: new Date().toISOString().replace(/\.\d{3}Z$/, 'Z'),
      channel: formState.channel,
      content: {
        subject: formState.subject.trim() || null,
        body: formState.body.trim() || null,
        urls,
        raw_headers: formState.rawHeaders.trim() || null,
      },
      sender: {
        sender_id: formState.senderId.trim() || null,
        display_name: formState.displayName.trim() || null,
        email_address: formState.emailAddress.trim() || null,
        phone_number: formState.phoneNumber.trim() || null,
        claimed_organization: formState.claimedOrganization.trim() || null,
        known_sender: formState.knownSender,
      },
      context: {
        user_initiated_contact: formState.userInitiatedContact,
        expected_communication: formState.expectedCommunication,
        claimed_transaction_id: formState.claimedTransactionId.trim() || null,
        vendor_id: formState.vendorId.trim() || null,
        invoice_id: formState.invoiceId.trim() || null,
        beneficiary_id: formState.beneficiaryId.trim() || null,
        amount_minor: amountMinor,
        currency,
      },
      attachments: [],
      provenance: {
        input_mode: formState.isDemo ? 'synthetic_demo' : 'user_submitted',
        is_synthetic_demo: Boolean(formState.isDemo),
      },
    };

    onSubmit(payload);
  };

  const allErrors = [...localErrors, ...(serverErrors || [])];

  return (
    <form className="panel form-panel" onSubmit={handleSubmit} noValidate>
      <div className="panel-header">
        <div>
          <h2>Triage Submission</h2>
          <p className="panel-subtitle">
            Submit an SMS, email, URL, or payment request for multi-signal analysis.
          </p>
        </div>
        {formState.isDemo && (
          <span className="badge badge-synthetic">Synthetic Demo: {formState.submissionId}</span>
        )}
      </div>

      {allErrors.length > 0 && (
        <div className="alert alert-error" role="alert">
          <strong>Validation Error</strong>
          <ul>
            {allErrors.map((err, idx) => (
              <li key={idx}>{err}</li>
            ))}
          </ul>
        </div>
      )}

      <div className="form-grid">
        <div className="field">
          <label htmlFor="channel">Channel</label>
          <select
            id="channel"
            value={formState.channel}
            onChange={(e) => updateField('channel', e.target.value)}
          >
            {CHANNELS.map((c) => (
              <option key={c.value} value={c.value}>
                {c.label}
              </option>
            ))}
          </select>
        </div>

        <div className="field">
          <label htmlFor="subject">Subject (optional)</label>
          <input
            id="subject"
            type="text"
            placeholder="e.g., Urgent invoice update"
            value={formState.subject}
            onChange={(e) => updateField('subject', e.target.value)}
          />
        </div>
      </div>

      <div className="field">
        <label htmlFor="body">
          Message Body {['sms', 'email', 'mixed'].includes(formState.channel) ? '*' : '(optional)'}
        </label>
        <textarea
          id="body"
          rows={4}
          placeholder="Paste message text here..."
          value={formState.body}
          onChange={(e) => updateField('body', e.target.value)}
        />
      </div>

      <div className="field">
        <label htmlFor="urls">
          URLs {formState.channel === 'url' ? '*' : '(optional, one per line)'}
        </label>
        <textarea
          id="urls"
          rows={2}
          placeholder="https://example.invalid/login"
          value={formState.urlsText}
          onChange={(e) => updateField('urlsText', e.target.value)}
        />
        <span className="field-hint">Parsed locally only — FraudLens never fetches or opens URLs.</span>
      </div>

      {/* Progressive Disclosure: Raw Email Headers */}
      <div className="disclosure">
        <button
          type="button"
          className="disclosure-toggle"
          aria-expanded={showHeaders}
          onClick={() => setShowHeaders((v) => !v)}
        >
          <span>{showHeaders ? '▾' : '▸'} Raw Email Headers (optional)</span>
        </button>
        {showHeaders && (
          <div className="disclosure-body">
            <div className="field">
              <label htmlFor="rawHeaders">Raw Headers</label>
              <textarea
                id="rawHeaders"
                rows={3}
                placeholder="Authentication-Results: mx.example.invalid; spf=pass; dkim=pass; dmarc=pass"
                value={formState.rawHeaders}
                onChange={(e) => updateField('rawHeaders', e.target.value)}
              />
            </div>
          </div>
        )}
      </div>

      {/* Progressive Disclosure: Sender Identity */}
      <div className="disclosure">
        <button
          type="button"
          className="disclosure-toggle"
          aria-expanded={showSender}
          onClick={() => setShowSender((v) => !v)}
        >
          <span>{showSender ? '▾' : '▸'} Sender Identity &amp; Organization Claim (optional)</span>
        </button>
        {showSender && (
          <div className="disclosure-body form-grid">
            <div className="field">
              <label htmlFor="senderId">Sender ID</label>
              <input
                id="senderId"
                type="text"
                placeholder="e.g., SENDER-01"
                value={formState.senderId}
                onChange={(e) => updateField('senderId', e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="displayName">Display Name</label>
              <input
                id="displayName"
                type="text"
                placeholder="e.g., Accounts Team"
                value={formState.displayName}
                onChange={(e) => updateField('displayName', e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="emailAddress">Email Address</label>
              <input
                id="emailAddress"
                type="email"
                placeholder="accounts@example.invalid"
                value={formState.emailAddress}
                onChange={(e) => updateField('emailAddress', e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="phoneNumber">Phone Number</label>
              <input
                id="phoneNumber"
                type="text"
                placeholder="+91-9800000000"
                value={formState.phoneNumber}
                onChange={(e) => updateField('phoneNumber', e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="claimedOrganization">Claimed Organization</label>
              <input
                id="claimedOrganization"
                type="text"
                placeholder="e.g., Example Ltd"
                value={formState.claimedOrganization}
                onChange={(e) => updateField('claimedOrganization', e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="knownSender">Known Sender?</label>
              <select
                id="knownSender"
                value={formState.knownSender}
                onChange={(e) => updateField('knownSender', e.target.value)}
              >
                {TRISTATE_OPTIONS.map((o) => (
                  <option key={o.value} value={o.value}>
                    {o.label}
                  </option>
                ))}
              </select>
            </div>
          </div>
        )}
      </div>

      {/* Progressive Disclosure: Financial & Interaction Context */}
      <div className="disclosure">
        <button
          type="button"
          className="disclosure-toggle"
          aria-expanded={showFinancial}
          onClick={() => setShowFinancial((v) => !v)}
        >
          <span>{showFinancial ? '▾' : '▸'} Financial &amp; Interaction Context (optional)</span>
        </button>
        {showFinancial && (
          <div className="disclosure-body form-grid">
            <div className="field">
              <label htmlFor="userInitiatedContact">User-Initiated Contact?</label>
              <select
                id="userInitiatedContact"
                value={formState.userInitiatedContact}
                onChange={(e) => updateField('userInitiatedContact', e.target.value)}
              >
                {TRISTATE_OPTIONS.map((o) => (
                  <option key={o.value} value={o.value}>
                    {o.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="expectedCommunication">Expected Communication?</label>
              <select
                id="expectedCommunication"
                value={formState.expectedCommunication}
                onChange={(e) => updateField('expectedCommunication', e.target.value)}
              >
                {TRISTATE_OPTIONS.map((o) => (
                  <option key={o.value} value={o.value}>
                    {o.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="vendorId">Vendor ID</label>
              <input
                id="vendorId"
                type="text"
                placeholder="e.g., VENDOR-101"
                value={formState.vendorId}
                onChange={(e) => updateField('vendorId', e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="invoiceId">Invoice ID</label>
              <input
                id="invoiceId"
                type="text"
                placeholder="e.g., INV-104"
                value={formState.invoiceId}
                onChange={(e) => updateField('invoiceId', e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="beneficiaryId">Beneficiary ID</label>
              <input
                id="beneficiaryId"
                type="text"
                placeholder="e.g., BEN-002"
                value={formState.beneficiaryId}
                onChange={(e) => updateField('beneficiaryId', e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="claimedTransactionId">Claimed Transaction ID</label>
              <input
                id="claimedTransactionId"
                type="text"
                placeholder="e.g., TX-101"
                value={formState.claimedTransactionId}
                onChange={(e) => updateField('claimedTransactionId', e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="amountDecimal">Amount</label>
              <input
                id="amountDecimal"
                type="text"
                inputMode="decimal"
                placeholder="e.g., 32000.00"
                value={formState.amountDecimal}
                onChange={(e) => updateField('amountDecimal', e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="currency">Currency (ISO 4217)</label>
              <select
                id="currency"
                value={formState.currency}
                onChange={(e) => updateField('currency', e.target.value)}
              >
                <option value="">-- None --</option>
                {SUPPORTED_CURRENCIES.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </div>
          </div>
        )}
      </div>

      <div className="form-actions">
        <button type="submit" className="btn btn-primary" disabled={loading}>
          {loading ? 'Analyzing...' : 'Run Threat Analysis'}
        </button>
        <button type="button" className="btn btn-secondary" onClick={onReset} disabled={loading}>
          Reset Form
        </button>
      </div>
    </form>
  );
}
