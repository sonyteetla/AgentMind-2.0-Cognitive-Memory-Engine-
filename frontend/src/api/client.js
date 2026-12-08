const API_BASE = import.meta.env.VITE_API_BASE || '';

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    ...options,
  });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      msg = err.detail || msg;
    } catch {
      // ignore non-json error
    }
    throw new Error(msg);
  }
  return res.json();
}

export const api = {
  health: () => request('/api/health'),
  chat: (payload) => request('/api/chat', { method: 'POST', body: JSON.stringify(payload) }),
  listConversations: (userId, sessionId) =>
    request(`/api/conversations?user_id=${encodeURIComponent(userId)}${sessionId ? `&session_id=${encodeURIComponent(sessionId)}` : ''}`),
  listWorkflows: (userId) => request(`/api/workflows?user_id=${encodeURIComponent(userId)}`),
  listMemories: (params) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== '') qs.append(k, String(v));
    });
    return request(`/api/memories?${qs.toString()}`);
  },
  createMemory: (payload) => request('/api/memories', { method: 'POST', body: JSON.stringify(payload) }),
  searchMemories: (payload) => request('/api/memories/search', { method: 'POST', body: JSON.stringify(payload) }),
  getMemory: (id, userId) => request(`/api/memories/${encodeURIComponent(id)}?user_id=${encodeURIComponent(userId)}`),
  updateMemory: (id, userId, payload) =>
    request(`/api/memories/${encodeURIComponent(id)}?user_id=${encodeURIComponent(userId)}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),
  deleteMemory: (id, userId) =>
    request(`/api/memories/${encodeURIComponent(id)}?user_id=${encodeURIComponent(userId)}`, { method: 'DELETE' }),
  runMaintenance: (userId) =>
    request(`/api/memories/maintenance?user_id=${encodeURIComponent(userId)}`, { method: 'POST' }),
  getGraph: (userId, includeHistorical = true) =>
    request(`/api/graph?user_id=${encodeURIComponent(userId)}&include_historical=${includeHistorical}`),
  resolveContradiction: (id, userId) =>
    request(`/api/graph/contradictions/${encodeURIComponent(id)}/resolve?user_id=${encodeURIComponent(userId)}`, { method: 'POST' }),
  getEpisodes: (userId) => request(`/api/episodes?user_id=${encodeURIComponent(userId)}`),
  getTwin: (userId) => request(`/api/twin?user_id=${encodeURIComponent(userId)}`),
  updateTwin: (userId, payload) =>
    request(`/api/twin?user_id=${encodeURIComponent(userId)}`, { method: 'PATCH', body: JSON.stringify(payload) }),
  getReflection: (userId) => request(`/api/reflection?user_id=${encodeURIComponent(userId)}`),
  submitFeedback: (payload) => request('/api/feedback', { method: 'POST', body: JSON.stringify(payload) }),
  validateLesson: (id, userId, approve = true) =>
    request(`/api/reflection/lessons/${encodeURIComponent(id)}/validate?user_id=${encodeURIComponent(userId)}&approve=${approve}`, { method: 'POST' }),
  getHealthDashboard: (userId) => request(`/api/health-dashboard?user_id=${encodeURIComponent(userId)}`),
  runHealthAction: (actionKey, userId) =>
    request(`/api/health-dashboard/action/${encodeURIComponent(actionKey)}?user_id=${encodeURIComponent(userId)}`, { method: 'POST' }),
  getAnalytics: (userId) => request(`/api/analytics?user_id=${encodeURIComponent(userId)}`),
  getSettings: () => request('/api/settings'),
  updateSettings: (payload) => request('/api/settings', { method: 'PATCH', body: JSON.stringify(payload) }),
  getAuditLogs: (userId) => request(`/api/audit?user_id=${encodeURIComponent(userId)}`),
  getLatestBenchmark: () => request('/api/benchmarks/latest'),
  runBenchmarks: () => request('/api/benchmarks/run', { method: 'POST' }),
};
