import React, { useState } from 'react';
import { Send, ShieldCheck, AlertTriangle, ThumbsUp, ThumbsDown, Sparkles } from 'lucide-react';
import { api } from '../api/client';

const PRESETS = [
  'I completed my Java project yesterday, and from now on I want to focus on Python and AI.',
  'I am working as a customer support executive but my goal is to become an AI developer.',
  'Actually I switched and I am working as an AI engineer. What is my current role?',
  'What role did I previously work in?',
  'What is the weather forecast in Paris?',
  'Fix it',
];

export default function WorkspaceView({ userId, sessionId, onActivity }) {
  const [message, setMessage] = useState('');
  const [includeHistorical, setIncludeHistorical] = useState(false);
  const [loading, setLoading] = useState(false);
  const [turns, setTurns] = useState([]);
  const [selectedTurn, setSelectedTurn] = useState(null);
  const [correctionText, setCorrectionText] = useState('');
  const [feedbackMsg, setFeedbackMsg] = useState('');
  const [error, setError] = useState('');

  async function handleSend(textOverride) {
    const text = (textOverride ?? message).trim();
    if (!text) return;
    setLoading(true);
    setError('');
    setFeedbackMsg('');
    try {
      const resp = await api.chat({
        user_id: userId,
        session_id: sessionId,
        message: text,
        include_historical: includeHistorical,
      });
      const entry = { query: text, response: resp };
      setTurns((prev) => [...prev, entry]);
      setSelectedTurn(entry);
      if (!textOverride) setMessage('');
      onActivity?.();
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  async function sendFeedback(rating) {
    if (!selectedTurn) return;
    try {
      const res = await api.submitFeedback({
        user_id: userId,
        session_id: sessionId,
        trace_id: selectedTurn.response.trace_id,
        rating,
        correction_text: rating === 'incorrect' && correctionText.trim() ? correctionText.trim() : null,
      });
      setFeedbackMsg(`Reflection recorded: ${res.status}`);
      setCorrectionText('');
      onActivity?.();
    } catch (e) {
      setError(e.message);
    }
  }

  const ev = selectedTurn?.response?.evidence;
  const res = selectedTurn?.response?.resolution;

  return (
    <div className="split-workspace">
      <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
          <div>
            <h2 style={{ margin: 0, fontSize: '1.05rem' }}>AI Interaction Workspace</h2>
            <p style={{ margin: '2px 0 0', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
              14-step Cognitive Memory Engine with Query Resolution, Hybrid Retrieval &amp; Temporal KG
            </p>
          </div>
          <label style={{ fontSize: '0.8rem', display: 'flex', alignItems: 'center', gap: 6 }}>
            <input
              type="checkbox"
              checked={includeHistorical}
              onChange={(e) => setIncludeHistorical(e.target.checked)}
            />
            Include Historical Facts
          </label>
        </div>

        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          {PRESETS.map((p, idx) => (
            <button
              key={idx}
              type="button"
              className="btn btn-sm"
              onClick={() => handleSend(p)}
              disabled={loading}
            >
              <Sparkles size={13} />
              {p.length > 42 ? `${p.slice(0, 42)}...` : p}
            </button>
          ))}
        </div>

        <div
          style={{
            minHeight: 280,
            maxHeight: 430,
            overflowY: 'auto',
            background: 'var(--surface-alt)',
            border: '1px solid var(--border)',
            borderRadius: 8,
            padding: 12,
            display: 'flex',
            flexDirection: 'column',
            gap: 12,
          }}
        >
          {turns.length === 0 ? (
            <div style={{ color: 'var(--text-muted)', fontSize: '0.88rem', textAlign: 'center', marginTop: 80 }}>
              Send a message or click a scenario preset above to inspect cognitive routing, Memory DNA updates, and XAI evidence.
            </div>
          ) : (
            turns.map((t, i) => (
              <div
                key={i}
                onClick={() => setSelectedTurn(t)}
                style={{
                  cursor: 'pointer',
                  padding: 10,
                  borderRadius: 8,
                  border: selectedTurn === t ? '1.5px solid var(--primary)' : '1px solid var(--border)',
                  background: '#fff',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
                  <strong style={{ fontSize: '0.85rem' }}>You: {t.query}</strong>
                  <span className="badge">{t.response.routing_status}</span>
                </div>
                <div style={{ fontSize: '0.86rem', whiteSpace: 'pre-wrap', color: 'var(--text-muted)' }}>
                  {t.response.answer}
                </div>
              </div>
            ))
          )}
        </div>

        {error && <div className="badge badge-danger">{error}</div>}

        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleSend();
          }}
          style={{ display: 'flex', gap: 8 }}
        >
          <input
            className="input"
            placeholder="Ask a question, store a preference/goal, or update a historical fact..."
            value={message}
            onChange={(e) => setMessage(e.target.value)}
            disabled={loading}
          />
          <button type="submit" className="btn btn-primary" disabled={loading}>
            <Send size={15} />
            {loading ? 'Processing...' : 'Send'}
          </button>
        </form>
      </div>

      <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <h3 style={{ margin: 0, fontSize: '0.98rem', display: 'flex', alignItems: 'center', gap: 6 }}>
            <ShieldCheck size={17} color="#4338ca" />
            Explainable AI (XAI) Evidence Panel
          </h3>
          {ev && <span className="badge badge-muted">{ev.processing_time_ms} ms</span>}
        </div>

        {!ev ? (
          <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>
            Factual execution traces, retrieved memory IDs, channel scores, and limitations will appear here.
          </p>
        ) : (
          <>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
              <span className="badge">Status: {ev.routing_decision}</span>
              <span className="badge badge-muted">Intent: {ev.intent}</span>
              <span className="badge badge-muted">
                Tokens: {ev.token_budget_used}/{ev.token_budget_limit}
              </span>
              <span className="badge badge-muted">LLM: {ev.llm_provider_used}</span>
              {ev.confidence !== null && ev.confidence !== undefined && (
                <span className="badge badge-success">
                  Calibrated Conf: {(ev.confidence * 100).toFixed(1)}%
                </span>
              )}
            </div>

            {res?.pronoun_rewrites?.length > 0 && (
              <div style={{ fontSize: '0.8rem', background: 'var(--primary-soft)', padding: 8, borderRadius: 6 }}>
                <strong>Query Resolution:</strong> {res.resolved_query}
              </div>
            )}

            <div>
              <strong style={{ fontSize: '0.82rem' }}>Workflow Decisions</strong>
              <ul style={{ margin: '4px 0 0', paddingLeft: 18, fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                {ev.workflow_decisions.map((d, i) => (
                  <li key={i}>{d}</li>
                ))}
              </ul>
            </div>

            <div>
              <strong style={{ fontSize: '0.82rem' }}>
                Retrieved Evidence ({ev.retrieved_items.length})
              </strong>
              {ev.retrieved_items.length === 0 ? (
                <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: 4 }}>
                  No memory items retrieved.
                </div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 6 }}>
                  {ev.retrieved_items.map((item) => (
                    <div
                      key={item.memory_id}
                      style={{
                        border: '1px solid var(--border)',
                        borderRadius: 6,
                        padding: 8,
                        fontSize: '0.78rem',
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                        <code>{item.memory_id}</code>
                        <span className="badge badge-success">score {item.rerank_score.toFixed(3)}</span>
                      </div>
                      <div style={{ marginBottom: 4 }}>{item.content}</div>
                      <div style={{ color: 'var(--text-muted)' }}>
                        {item.memory_type} · {item.storage_tier} · channels: {item.channels.join(', ')}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {ev.graph_paths.length > 0 && (
              <div>
                <strong style={{ fontSize: '0.82rem' }}>Temporal Knowledge Graph Paths</strong>
                <ul style={{ margin: '4px 0 0', paddingLeft: 18, fontSize: '0.8rem' }}>
                  {ev.graph_paths.map((gp, idx) => (
                    <li key={idx}>{gp}</li>
                  ))}
                </ul>
              </div>
            )}

            {ev.memory_mutations.length > 0 && (
              <div>
                <strong style={{ fontSize: '0.82rem' }}>Memory Mutations</strong>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 4, marginTop: 4 }}>
                  {ev.memory_mutations.map((m, idx) => (
                    <div key={idx} style={{ fontSize: '0.78rem' }}>
                      <span className="badge badge-warning">{m.action}</span> {m.reason}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {ev.limitations.length > 0 && (
              <div style={{ background: 'var(--warning-soft)', padding: 8, borderRadius: 6, fontSize: '0.78rem' }}>
                <strong style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                  <AlertTriangle size={13} /> Uncertainty &amp; Limitations
                </strong>
                <ul style={{ margin: '4px 0 0', paddingLeft: 16 }}>
                  {ev.limitations.map((lim, i) => (
                    <li key={i}>{lim}</li>
                  ))}
                </ul>
              </div>
            )}

            <div style={{ borderTop: '1px solid var(--border)', paddingTop: 10 }}>
              <strong style={{ fontSize: '0.82rem' }}>Feedback &amp; Reflection Trigger</strong>
              <div style={{ display: 'flex', gap: 8, marginTop: 6 }}>
                <button type="button" className="btn btn-sm" onClick={() => sendFeedback('helpful')}>
                  <ThumbsUp size={13} /> Helpful
                </button>
                <button type="button" className="btn btn-sm btn-danger" onClick={() => sendFeedback('incorrect')}>
                  <ThumbsDown size={13} /> Incorrect / Correct
                </button>
              </div>
              <input
                className="input"
                style={{ marginTop: 6 }}
                placeholder="Optional factual correction (triggers Reflection Engine)..."
                value={correctionText}
                onChange={(e) => setCorrectionText(e.target.value)}
              />
              {feedbackMsg && (
                <div style={{ marginTop: 6 }} className="badge badge-success">
                  {feedbackMsg}
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
