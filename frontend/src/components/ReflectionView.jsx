import React, { useEffect, useState } from 'react';
import { Lightbulb, Check, X } from 'lucide-react';
import { api } from '../api/client';

export default function ReflectionView({ userId, refreshTick, onActivity }) {
  const [data, setData] = useState({ lessons: [], replay_history: [] });

  async function load() {
    const res = await api.getReflection(userId);
    setData(res);
  }

  useEffect(() => {
    load().catch(() => {});
  }, [userId, refreshTick]);

  async function validate(lessonId, approve) {
    await api.validateLesson(lessonId, userId, approve);
    await load();
    onActivity?.();
  }

  return (
    <div className="grid-2">
      <div className="card">
        <h3 style={{ margin: '0 0 12px', fontSize: '0.98rem', display: 'flex', alignItems: 'center', gap: 6 }}>
          <Lightbulb size={16} color="#d97706" /> Evidence-Backed Reflective Lessons ({data.lessons.length})
        </h3>
        {data.lessons.length === 0 ? (
          <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>
            Submit feedback or trigger NO_EVIDENCE gaps in the Interaction Workspace to generate candidate lessons.
          </p>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            {data.lessons.map((les) => (
              <div key={les.lesson_id} style={{ border: '1px solid var(--border)', borderRadius: 8, padding: 10, fontSize: '0.82rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                  <span className="badge badge-muted">{les.trigger_type}</span>
                  <span className={`badge ${les.status === 'validated' ? 'badge-success' : les.status === 'rejected' ? 'badge-danger' : 'badge-warning'}`}>
                    {les.status} (support={les.supporting_count})
                  </span>
                </div>
                <div style={{ fontWeight: 600 }}>{les.candidate_lesson}</div>
                <div style={{ color: 'var(--text-muted)', marginTop: 4 }}>{les.problem_summary}</div>
                {les.status === 'candidate' && (
                  <div style={{ display: 'flex', gap: 6, marginTop: 8 }}>
                    <button type="button" className="btn btn-primary btn-sm" onClick={() => validate(les.lesson_id, true)}>
                      <Check size={12} /> Validate
                    </button>
                    <button type="button" className="btn btn-danger btn-sm" onClick={() => validate(les.lesson_id, false)}>
                      <X size={12} /> Reject
                    </button>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="card">
        <h3 style={{ margin: '0 0 12px', fontSize: '0.98rem' }}>Experience Replay Log ({data.replay_history.length})</h3>
        {data.replay_history.length === 0 ? (
          <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>No experience replay entries yet.</p>
        ) : (
          <table className="table">
            <thead>
              <tr>
                <th>Query</th>
                <th>Outcome</th>
                <th>Correction / Rating</th>
              </tr>
            </thead>
            <tbody>
              {data.replay_history.map((r, i) => (
                <tr key={i}>
                  <td>{r.query || r.trace_id}</td>
                  <td>
                    <span className={`badge ${r.success ? 'badge-success' : 'badge-warning'}`}>
                      {r.success ? 'Success' : r.failure_reason || 'Needs Improvement'}
                    </span>
                  </td>
                  <td style={{ fontSize: '0.78rem' }}>
                    {r.rating ? `${r.rating}: ` : ''}
                    {r.correction_text || r.routing_status || '-'}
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
