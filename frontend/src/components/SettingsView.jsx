import React, { useEffect, useState } from 'react';
import { Settings, Shield, Save } from 'lucide-react';
import { api } from '../api/client';

export default function SettingsView({ userId, refreshTick, onActivity }) {
  const [cfg, setCfg] = useState(null);
  const [logs, setLogs] = useState([]);
  const [saved, setSaved] = useState('');

  useEffect(() => {
    api.getSettings().then(setCfg).catch(() => {});
    api.getAuditLogs(userId).then((r) => setLogs(r.logs || [])).catch(() => {});
  }, [userId, refreshTick]);

  async function handleSave(e) {
    e.preventDefault();
    if (!cfg) return;
    const updated = await api.updateSettings({
      llm_provider: cfg.llm_provider,
      llm_model: cfg.llm_model,
      llm_base_url: cfg.llm_base_url,
      context_token_budget: Number(cfg.context_token_budget),
      ambiguity_delta: Number(cfg.ambiguity_delta),
    });
    setCfg(updated);
    setSaved('Runtime settings updated.');
    onActivity?.();
  }

  async function handleMaintenance() {
    const res = await api.runMaintenance(userId);
    setSaved(`Maintenance complete: expired=${res.expired}, archived=${res.archived}, consolidated=${res.consolidated}`);
    onActivity?.();
  }

  if (!cfg) return <div className="card">Loading settings...</div>;

  return (
    <div className="grid-2">
      <form onSubmit={handleSave} className="card" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        <h3 style={{ margin: 0, fontSize: '0.98rem', display: 'flex', alignItems: 'center', gap: 6 }}>
          <Settings size={16} color="#4338ca" /> Engine &amp; Memory Controls
        </h3>

        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          <span className="badge badge-muted">Storage: {cfg.storage_backend}</span>
          <span className="badge badge-muted">Embedder: {cfg.embedding_backend}</span>
          <span className="badge badge-muted">NER: {cfg.ner_backend}</span>
        </div>

        <div>
          <label style={{ fontSize: '0.8rem', fontWeight: 600 }}>LLM Provider</label>
          <select
            className="select"
            value={cfg.llm_provider}
            onChange={(e) => setCfg({ ...cfg, llm_provider: e.target.value })}
          >
            <option value="local_rule">local_rule (Zero-Dependency Grounded Synthesizer)</option>
            <option value="ollama">ollama (Local Model)</option>
            <option value="openai_compatible">openai_compatible (External API)</option>
          </select>
        </div>

        <div className="grid-2">
          <div>
            <label style={{ fontSize: '0.8rem', fontWeight: 600 }}>LLM Model</label>
            <input className="input" value={cfg.llm_model} onChange={(e) => setCfg({ ...cfg, llm_model: e.target.value })} />
          </div>
          <div>
            <label style={{ fontSize: '0.8rem', fontWeight: 600 }}>LLM Base URL</label>
            <input className="input" value={cfg.llm_base_url} onChange={(e) => setCfg({ ...cfg, llm_base_url: e.target.value })} />
          </div>
        </div>

        <div className="grid-2">
          <div>
            <label style={{ fontSize: '0.8rem', fontWeight: 600 }}>Context Token Budget</label>
            <input
              type="number"
              className="input"
              value={cfg.context_token_budget}
              onChange={(e) => setCfg({ ...cfg, context_token_budget: e.target.value })}
            />
          </div>
          <div>
            <label style={{ fontSize: '0.8rem', fontWeight: 600 }}>Ambiguity Margin Delta</label>
            <input
              type="number"
              step="0.01"
              className="input"
              value={cfg.ambiguity_delta}
              onChange={(e) => setCfg({ ...cfg, ambiguity_delta: e.target.value })}
            />
          </div>
        </div>

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button type="submit" className="btn btn-primary">
            <Save size={14} /> Save Settings
          </button>
          <button type="button" className="btn" onClick={handleMaintenance}>
            Run Lifecycle Sweep
          </button>
        </div>

        {saved && <div className="badge badge-success">{saved}</div>}
      </form>

      <div className="card">
        <h3 style={{ margin: '0 0 12px', fontSize: '0.98rem', display: 'flex', alignItems: 'center', gap: 6 }}>
          <Shield size={16} color="#047857" /> Security &amp; Mutation Audit Log ({logs.length})
        </h3>
        {logs.length === 0 ? (
          <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>No audit entries yet.</p>
        ) : (
          <table className="table">
            <thead>
              <tr>
                <th>Action</th>
                <th>Resource</th>
                <th>Outcome</th>
              </tr>
            </thead>
            <tbody>
              {logs.slice(0, 20).map((log) => (
                <tr key={log.audit_id}>
                  <td><strong>{log.action}</strong></td>
                  <td style={{ fontSize: '0.76rem' }}>{log.resource_type}: {log.resource_id || '-'}</td>
                  <td>
                    <span className={`badge ${log.outcome === 'allowed' ? 'badge-success' : 'badge-danger'}`}>
                      {log.outcome}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
