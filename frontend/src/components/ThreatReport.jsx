import React from 'react';

const POLICY_LABELS = {
  'POL-001': 'Unverified new or changed beneficiary',
  'POL-002': 'Request to disclose OTP, password, or recovery secret',
  'POL-003': 'Authoritative organization domain mismatch',
  'POL-004': 'Duplicate invoice payment request',
  'POL-005': 'Suspicious mailbox rule or anomalous session linked to financial request',
};

const OUTCOME_META = {
  HIGH_RISK: {
    label: 'HIGH RISK',
    className: 'outcome-high',
    note: 'Critical threat indicator or multiple independent high-severity failures detected.',
  },
  REVIEW_REQUIRED: {
    label: 'REVIEW REQUIRED',
    className: 'outcome-review',
    note: 'Policy trigger, medium/high finding, or missing critical verification evidence requires human review.',
  },
  LOW_RISK: {
    label: 'LOW RISK',
    className: 'outcome-low',
    note: 'No significant threat evidence detected in supplied inputs. Note: LOW_RISK never guarantees safety.',
  },
};

const MODULE_TITLES = {
  message_intelligence: 'Message Intelligence',
  sender_intelligence: 'Sender Intelligence',
  technical_intelligence: 'Technical Intelligence',
  behavioural_intelligence: 'Behavioural Intelligence',
  financial_intelligence: 'Financial Intelligence',
};

function formatJsonValue(val) {
  if (val === null || val === undefined) return 'null';
  if (typeof val === 'string' || typeof val === 'number' || typeof val === 'boolean') {
    return String(val);
  }
  return JSON.stringify(val);
}

export default function ThreatReport({ report }) {
  if (!report) {
    return (
      <div className="panel report-empty">
        <h2>Explainable Threat Report</h2>
        <p>
          Select a synthetic demo scenario above or submit a custom message/payment request to
          inspect module findings, evidence provenance, and mandatory policy evaluations.
        </p>
      </div>
    );
  }

  const outcomeInfo = OUTCOME_META[report.overall_outcome] || OUTCOME_META.REVIEW_REQUIRED;
  const failedOrUnavailable = (report.module_results || []).filter(
    (m) => m.status === 'failed' || m.status === 'unavailable'
  );

  return (
    <div className="panel report-panel">
      {/* Classification Header */}
      <div className={`outcome-banner ${outcomeInfo.className}`}>
        <div className="outcome-top">
          <div>
            <span className="outcome-kicker">Final Triage Classification</span>
            <h2 className="outcome-title">{outcomeInfo.label}</h2>
          </div>
          <div className="outcome-badges">
            {report.is_synthetic_demo && (
              <span className="badge badge-synthetic">SYNTHETIC DEMO DATA</span>
            )}
            <span className="badge badge-neutral">Contract v{report.contract_version}</span>
            <span className="badge badge-neutral">ID: {report.submission_id}</span>
          </div>
        </div>
        <p className="outcome-note">{outcomeInfo.note}</p>
        <p className="score-note">
          Numeric Risk Score: <strong>Not applicable (null)</strong> — FraudLens AI uses deterministic
          policy precedence and severity fusion rather than uncalibrated percentage scores.
        </p>
      </div>

      {failedOrUnavailable.length > 0 && (
        <div className="alert alert-warning" role="status">
          <strong>Partial Analysis Notice:</strong>{' '}
          {failedOrUnavailable.map((m) => `${m.module_name} (${m.status})`).join(', ')}. Results
          remain conservative where critical evidence is unavailable.
        </div>
      )}

      {/* Mandatory Policy Triggers */}
      <section className="report-section">
        <h3>Mandatory Policy Triggers</h3>
        {report.policy_triggers.length === 0 ? (
          <p className="muted">No mandatory policies triggered.</p>
        ) : (
          <div className="policy-list">
            {report.policy_triggers.map((pol) => (
              <div key={pol} className="policy-chip">
                <strong>{pol}</strong>
                <span>{POLICY_LABELS[pol] || 'Mandatory policy triggered'}</span>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Rationale & Recommended Actions */}
      <div className="two-col">
        <section className="report-section">
          <h3>Rationale</h3>
          <ul className="clean-list">
            {report.rationale.map((line, idx) => (
              <li key={idx}>{line}</li>
            ))}
          </ul>
        </section>

        <section className="report-section">
          <h3>Recommended Actions</h3>
          <ul className="clean-list">
            {report.recommended_actions.map((act, idx) => (
              <li key={idx}>{act}</li>
            ))}
          </ul>
        </section>
      </div>

      {/* Missing Information */}
      {report.missing_information.length > 0 && (
        <section className="report-section">
          <h3>Missing Information ({report.missing_information.length})</h3>
          <ul className="clean-list missing-list">
            {report.missing_information.map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>
        </section>
      )}

      {/* Five Intelligence Modules */}
      <section className="report-section">
        <h3>Intelligence Modules ({report.module_results.length} / 5)</h3>
        <div className="modules-stack">
          {report.module_results.map((mr) => (
            <div key={mr.module_name} className="module-card">
              <div className="module-card-header">
                <div>
                  <h4>{MODULE_TITLES[mr.module_name] || mr.module_name}</h4>
                  <code className="module-id">{mr.module_name}</code>
                </div>
                <span className={`badge badge-mod-${mr.status}`}>{mr.status.toUpperCase()}</span>
              </div>

              {mr.model_metadata && (
                <div className="model-meta">
                  <strong>Classifier Output (not fraud probability):</strong>{' '}
                  <span>
                    predicted_class=<code>{mr.model_metadata.predicted_class}</code>
                  </span>
                  {mr.model_metadata.class_scores && (
                    <span>
                      {' '}
                      | class_scores: ham={Number(mr.model_metadata.class_scores.ham).toFixed(4)},
                      spam={Number(mr.model_metadata.class_scores.spam).toFixed(4)}
                    </span>
                  )}
                  {mr.model_metadata.model_version && (
                    <span> | version={mr.model_metadata.model_version}</span>
                  )}
                </div>
              )}

              {mr.findings.length === 0 ? (
                <p className="muted small">No findings emitted by this module.</p>
              ) : (
                <div className="findings-list">
                  {mr.findings.map((f) => (
                    <div key={f.finding_id} className={`finding-item finding-${f.status.toLowerCase()}`}>
                      <div className="finding-top">
                        <span className={`badge badge-status-${f.status.toLowerCase()}`}>
                          {f.status}
                        </span>
                        <span className={`badge badge-sev-${f.severity.toLowerCase()}`}>
                          {f.severity}
                        </span>
                        <code className="finding-code">{f.code}</code>
                        <span className="finding-title">{f.title}</span>
                      </div>
                      <p className="finding-summary">{f.summary}</p>
                      <div className="finding-meta">
                        <span>Observed: <code>{formatJsonValue(f.observed_value)}</code></span>
                        <span>Baseline: <code>{formatJsonValue(f.expected_or_baseline)}</code></span>
                        {f.source_reference && <span>Source Ref: <code>{f.source_reference}</code></span>}
                        {f.timestamp && <span>Timestamp: <code>{f.timestamp}</code></span>}
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {mr.evidence.length > 0 && (
                <div className="evidence-block">
                  <h5>Evidence Provenance ({mr.evidence.length})</h5>
                  <ul className="evidence-list">
                    {mr.evidence.map((ev) => (
                      <li key={ev.evidence_id}>
                        <span className={`badge badge-ev-${ev.evidence_type}`}>
                          {ev.evidence_type}
                        </span>{' '}
                        <span>{ev.description}</span>{' '}
                        <span className="muted">
                          [{ev.source_type}
                          {ev.source_reference ? ` · ${ev.source_reference}` : ''}
                          {ev.observed_at ? ` · ${ev.observed_at}` : ''}]
                        </span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {mr.missing_information.length > 0 && (
                <div className="module-missing">
                  <strong>Module Missing Info:</strong> {mr.missing_information.join(' | ')}
                </div>
              )}
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
