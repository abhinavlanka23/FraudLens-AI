const API_BASE = import.meta.env.VITE_API_BASE_URL || '';

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/api/v1/health`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
  });
  const data = await res.json().catch(() => null);
  return { ok: res.ok, status: res.status, data };
}

export async function fetchDemoScenarios() {
  const res = await fetch(`${API_BASE}/api/v1/demos`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
  });
  if (!res.ok) {
    throw new Error(`Failed to load demo scenarios (HTTP ${res.status})`);
  }
  const data = await res.json();
  return data.scenarios || [];
}

export async function submitAnalysis(submissionPayload) {
  const res = await fetch(`${API_BASE}/api/v1/analyze`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify(submissionPayload),
  });
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    const err = new Error(data?.message || `Request failed with HTTP ${res.status}`);
    err.status = res.status;
    err.errorCode = data?.error_code || 'INTERNAL_ERROR';
    err.fieldErrors = data?.field_errors || [];
    throw err;
  }
  return data;
}
