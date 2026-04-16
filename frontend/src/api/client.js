const API_BASE = '';

async function request(url, options = {}) {
  const res = await fetch(`${API_BASE}${url}`, options);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: 'Request failed' }));
    throw new Error(err.error || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function getModelStatus() {
  return request('/api/model-info');
}

export async function getMetrics() {
  return request('/api/metrics');
}

export async function predictImage(file, patientId) {
  const formData = new FormData();
  formData.append('image', file);
  if (patientId) formData.append('patient_id', patientId);
  return request('/api/predict', { method: 'POST', body: formData });
}

export async function getPatients() {
  return request('/api/patients');
}

export async function createPatient(data) {
  return request('/api/patients', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
}

export async function deletePatient(id) {
  return request(`/api/patients/${id}`, { method: 'DELETE' });
}

export async function getHistory() {
  return request('/api/history');
}
