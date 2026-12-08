import React, { useEffect, useState } from 'react';
import { Workflow } from 'lucide-react';
import { api } from '../api/client';

export default function WorkflowView({ userId, refreshTick }) {
  const [traces, setTraces] = useState([]);
  const [selected, setSelected] = useState(null);

  useEffect(() => {
    api.listWorkflows(userId).then((res) => {
      const list = res.traces || [];
      setTraces(list);
      if (list.length > 0 && !selected) setSelected(list[0]);
    }).catch(() => {});
  }, [userId, refreshTick]);

  return (
    <div className="split-workspace">
      <div className="card">
        <h3 style={{ margin: '0 0 12px', fontSize: '0.98rem', display: 'flex', alignItems: 'center', gap: 6 }}>
          <Workflow size={16} color="#4338ca" /> Recent Workflow Executions ({traces.length})
        </h3>
        {traces.length === 0 ? (
          <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>No workflow traces recorded yet.</p>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            {traces.map((tr) => (
              <div
                key={tr.trace_id}
                onClick={() => setSelected(tr)}
                style={{
                  cursor: 'pointer',
                  padding: 10,
                  borderRadius: 8,
                  border: selected?.trace_id === tr.trace_id ? '1.5px solid var(--primary)' : '1px solid var(--border)',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                  <code style={{ fontSize: '0.76rem' }}>{tr.trace_id}</code>
                  <span className="badge">{tr.routing_status}</span>
                </div>
                <div style={{ fontSize: '0.84rem', fontWeight: 500 }}>{tr.raw_query}</div>
                <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginTop: 4 }}>
                  {tr.total_duration_ms} ms · {tr.steps?.length || 0} steps · retries: {tr.retrieval_retries}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="card">
        <h3 style={{ margin: '0 0 12px', fontSize: '0.98rem' }}>Step-by-Step Pipeline Telemetry</h3>
        {!selected ? (
          <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>Select a workflow trace to inspect step timings.</p>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ fontSize: '0.82rem', background: 'var(--surface-alt)', padding: 8, borderRadius: 6 }}>
              <strong>Resolved Query:</strong> {selected.resolved_query}
            </div>
            {selected.steps.map((st, idx) => (
              <div key={idx} style={{ border: '1px solid var(--border)', borderRadius: 8, padding: 10, fontSize: '0.82rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <strong>{st.step_name}</strong>
                  <div style={{ display: 'flex', gap: 6 }}>
                    <span className={`badge ${st.status === 'completed' ? 'badge-success' : 'badge-warning'}`}>
                      {st.status}
                    </span>
                    <span className="badge badge-muted">{st.duration_ms} ms</span>
                  </div>
                </div>
                <div style={{ marginTop: 4, color: 'var(--text-muted)' }}>{st.summary}</div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
