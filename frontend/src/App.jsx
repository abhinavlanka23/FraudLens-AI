import React, { useEffect, useState } from 'react';
import SubmissionForm, {
  createInitialFormState,
  submissionToFormState,
} from './components/SubmissionForm';
import ThreatReport from './components/ThreatReport';
import { fetchDemoScenarios, fetchHealth, submitAnalysis } from './utils/api';

export default function App() {
  const [health, setHealth] = useState({ status: 'checking', contract_version: '1.1' });
  const [demos, setDemos] = useState([]);
  const [formState, setFormState] = useState(createInitialFormState);
  const [report, setReport] = useState(null);
  const [loading, setLoading] = useState(false);
  const [networkError, setNetworkError] = useState(null);
  const [serverErrors, setServerErrors] = useState([]);

  const checkBackend = async () => {
    try {
      const res = await fetchHealth();
      if (res.ok && res.data?.status === 'ready') {
        setHealth({ status: 'ready', contract_version: res.data.contract_version });
      } else {
        setHealth({ status: 'unavailable', contract_version: '1.1' });
      }
    } catch {
      setHealth({ status: 'unreachable', contract_version: '1.1' });
    }
  };

  useEffect(() => {
    checkBackend();
    fetchDemoScenarios()
      .then((list) => setDemos(list))
      .catch(() => setDemos([]));
  }, []);

  const runSubmission = async (payload) => {
    setLoading(true);
    setNetworkError(null);
    setServerErrors([]);
    try {
      const result = await submitAnalysis(payload);
      setReport(result);
    } catch (err) {
      if (err.fieldErrors && err.fieldErrors.length > 0) {
        setServerErrors(err.fieldErrors);
      } else if (err.status) {
        setNetworkError(`${err.errorCode || 'ERROR'}: ${err.message}`);
      } else {
        setNetworkError('Unable to reach FraudLens backend API. Verify the FastAPI server is running.');
      }
    } finally {
      setLoading(false);
    }
  };

  const handleDemoSelect = (scenario) => {
    setFormState(submissionToFormState(scenario.submission));
    runSubmission(scenario.submission);
  };

  const handleReset = () => {
    setFormState(createInitialFormState());
    setReport(null);
    setNetworkError(null);
    setServerErrors([]);
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <span className="brand-mark">FL</span>
            <div>
              <h1>FraudLens AI</h1>
              <p>Explainable Multi-Signal Fraud &amp; Financial-Threat Triage (v1.1)</p>
            </div>
          </div>

          <div className="topbar-right">
            <span className={`health-pill health-${health.status}`}>
              Backend: {health.status.toUpperCase()}
            </span>
            <button type="button" className="btn btn-outline-light" onClick={handleReset}>
              New Analysis
            </button>
          </div>
        </div>
      </header>

      <main className="main-container">
        {(health.status === 'unavailable' || health.status === 'unreachable') && (
          <div className="alert alert-error" role="alert">
            <strong>Backend Unavailable:</strong> Cannot connect to the FraudLens API at{' '}
            <code>/api/v1/health</code>. Start Uvicorn on port 8000 and{' '}
            <button type="button" className="link-btn" onClick={checkBackend}>
              retry connection
            </button>
            .
          </div>
        )}

        {networkError && (
          <div className="alert alert-error" role="alert">
            <strong>Request Error:</strong> {networkError}
          </div>
        )}

        {/* Canonical Demo Scenario Selector */}
        <section className="demo-bar" aria-label="Synthetic Demo Scenarios">
          <div className="demo-bar-header">
            <div>
              <h2>Canonical Demonstration Scenarios</h2>
              <p>
                All scenarios use labelled synthetic records and execute through the real five-module
                backend pipeline.
              </p>
            </div>
            <span className="badge badge-synthetic">Synthetic Demo Mode</span>
          </div>

          {demos.length === 0 ? (
            <p className="muted small">
              Demo scenarios will appear once the backend API is reachable.
            </p>
          ) : (
            <div className="demo-grid">
              {demos.map((sc) => (
                <button
                  key={sc.submission_id}
                  type="button"
                  className={`demo-card ${
                    formState.isDemo && formState.submissionId === sc.submission_id ? 'active' : ''
                  }`}
                  onClick={() => handleDemoSelect(sc)}
                  disabled={loading}
                >
                  <div className="demo-card-top">
                    <strong>{sc.title}</strong>
                    <code>{sc.submission_id}</code>
                  </div>
                  <span>{sc.description}</span>
                </button>
              ))}
            </div>
          )}
        </section>

        <div className="workspace-grid">
          <div className="workspace-col">
            <SubmissionForm
              formState={formState}
              onChange={setFormState}
              onSubmit={runSubmission}
              onReset={handleReset}
              loading={loading}
              serverErrors={serverErrors}
            />
          </div>

          <div className="workspace-col">
            {loading ? (
              <div className="panel report-loading" role="status">
                <div className="spinner" aria-hidden="true" />
                <p>Running five intelligence modules and evaluating mandatory policies...</p>
              </div>
            ) : (
              <ThreatReport report={report} />
            )}
          </div>
        </div>
      </main>
    </div>
  );
}
