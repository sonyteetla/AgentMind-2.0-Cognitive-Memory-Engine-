import React, { useEffect, useState } from 'react';
import { Activity, Wrench } from 'lucide-react';
import { api } from '../api/client';

export default function HealthView({ userId, refreshTick, onActivity }) {
  const [report, setReport] = useState(null);
  const [actionResult, setActionResult] = useState('');

  async function loadHealth() {
    const res = await api.getHealthDashboard(userId);
    setReport(res);
  }

  useEffect(() => {
    loadHealth().catch(() => {});
  }, [userId, refreshTick]);

  async function triggerAction(key) {
    const res = await api.runHealthAction(key, userId);
    setActionResult(`Executed ${key}: ${JSON.stringify(res)}`);
    await loadHealth();
    onActivity?.();
  }

  if (!report) return <div className="card">Loading Memory Health Dashboard...</div>;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div className="grid-4">
        <div className="kpi-card">
          <div className="kpi-label">Active / All Memories</div>
          <div className="kpi-value">{report.total_active_memories} / {report.total_memories_all_states}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Duplicates / Contradictions</div>
          <div className="kpi-value">{report.duplicate_candidates} / {report.unresolved_contradictions}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Expired / Stale / Pinned</div>
          <div className="kpi-value">{report.expired_memories} / {report.stale_memories} / {report.pinned_memories}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Memory Utilization Rate</div>
          <div className="kpi-value">{(report.memory_utilization_rate * 100).toFixed(1)}%</div>
        </div>
      </div>

      <div className="grid-3">
        <div className="card">
          <h3 style={{ margin: '0 0 8px', fontSize: '0.94rem' }}>Confidence Distribution</h3>
          {Object.entries(report.confidence_distribution).map(([k, v]) => (
            <div key={k} style={{ display: 'flex', justifyContent: 'space-between', padding: '5px 0', fontSize: '0.84rem' }}>
              <span>{k}</span>
              <strong>{v}</strong>
            </div>
          ))}
        </div>

        <div className="card">
          <h3 style={{ margin: '0 0 8px', fontSize: '0.94rem' }}>Tier &amp; Retention Breakdown</h3>
          {Object.entries(report.storage_tier_distribution).map(([k, v]) => (
            <div key={k} style={{ display: 'flex', justifyContent: 'space-between', padding: '4px 0', fontSize: '0.84rem' }}>
              <span>Tier {k}</span>
              <strong>{v}</strong>
            </div>
          ))}
          <hr style={{ border: 'none', borderTop: '1px solid var(--border)', margin: '8px 0' }} />
          {Object.entries(report.retention_policy_distribution).map(([k, v]) => (
            <div key={k} style={{ display: 'flex', justifyContent: 'space-between', padding: '4px 0', fontSize: '0.84rem' }}>
              <span>Policy: {k}</span>
              <strong>{v}</strong>
            </div>
          ))}
        </div>

        <div className="card">
          <h3 style={{ margin: '0 0 8px', fontSize: '0.94rem' }}>Retrieval &amp; Feedback Outcomes</h3>
          <div style={{ fontSize: '0.84rem', display: 'flex', flexDirection: 'column', gap: 5 }}>
            <div>Success Rate: <strong>{(report.retrieval_success_rate * 100).toFixed(1)}%</strong></div>
            <div>Avg / P95 Latency: <strong>{report.avg_retrieval_latency_ms} / {report.p95_retrieval_latency_ms} ms</strong></div>
            <div>Superseded Historical Facts: <strong>{report.superseded_facts_count}</strong></div>
            <div>Storage Backend: <code>{report.storage_backend}</code></div>
            {Object.entries(report.feedback_outcomes).map(([k, v]) => (
              <div key={k}>Feedback ({k}): <strong>{v}</strong></div>
            ))}
          </div>
        </div>
      </div>

      <div className="card">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 12 }}>
          <h3 style={{ margin: 0, fontSize: '0.98rem', display: 'flex', alignItems: 'center', gap: 6 }}>
            <Activity size={16} color="#4338ca" /> Actionable Maintenance &amp; Recommendations
          </h3>
          <div style={{ display: 'flex', gap: 8 }}>
            <button type="button" className="btn btn-sm" onClick={() => triggerAction('consolidate')}>
              <Wrench size={13} /> Run Decay &amp; Consolidation
            </button>
            <button type="button" className="btn btn-sm" onClick={() => triggerAction('merge_duplicates')}>
              <Wrench size={13} /> Merge Duplicates
            </button>
          </div>
        </div>

        {actionResult && <div className="badge badge-success" style={{ marginBottom: 10 }}>{actionResult}</div>}

        {report.recommendations.length === 0 ? (
          <p style={{ color: 'var(--success)', fontSize: '0.86rem', margin: 0 }}>
            All cognitive memory health checks passed with no urgent maintenance required.
          </p>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            {report.recommendations.map((rec) => (
              <div
                key={rec.recommendation_id}
                style={{
                  border: '1px solid var(--border)',
                  borderRadius: 8,
                  padding: 10,
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  gap: 12,
                }}
              >
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <span className={`badge ${rec.severity === 'critical' ? 'badge-danger' : rec.severity === 'warning' ? 'badge-warning' : ''}`}>
                      {rec.severity}
                    </span>
                    <strong>{rec.title}</strong>
                  </div>
                  <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginTop: 4 }}>{rec.description}</div>
                </div>
                <button type="button" className="btn btn-primary btn-sm" onClick={() => triggerAction(rec.action_key)}>
                  Execute
                </button>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
