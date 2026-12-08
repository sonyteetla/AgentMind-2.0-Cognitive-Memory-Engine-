import React, { useEffect, useState } from 'react';
import { History, Layers } from 'lucide-react';
import { api } from '../api/client';

export default function HistoryView({ userId, refreshTick }) {
  const [conv, setConv] = useState({ turns: [], sessions: {} });
  const [epData, setEpData] = useState({ episodes: [], topics: [] });

  useEffect(() => {
    api.listConversations(userId).then(setConv).catch(() => {});
    api.getEpisodes(userId).then(setEpData).catch(() => {});
  }, [userId, refreshTick]);

  return (
    <div className="grid-2">
      <div className="card">
        <h3 style={{ margin: '0 0 12px', fontSize: '0.98rem', display: 'flex', alignItems: 'center', gap: 6 }}>
          <History size={16} color="#4338ca" /> Conversation History ({conv.turns.length} turns)
        </h3>
        {conv.turns.length === 0 ? (
          <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>No recorded interactions yet.</p>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            {conv.turns.map((t, idx) => (
              <div key={idx} style={{ border: '1px solid var(--border)', borderRadius: 8, padding: 10, fontSize: '0.82rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                  <span className="badge badge-muted">Session: {t.session_id}</span>
                  <span className="badge">{t.routing_status}</span>
                </div>
                <div><strong>User:</strong> {t.user_message}</div>
                <div style={{ marginTop: 4, color: 'var(--text-muted)', whiteSpace: 'pre-wrap' }}>
                  <strong>AgentMind:</strong> {t.assistant_answer}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="card">
        <h3 style={{ margin: '0 0 12px', fontSize: '0.98rem', display: 'flex', alignItems: 'center', gap: 6 }}>
          <Layers size={16} color="#0891b2" /> Hierarchical Episodes &amp; Topics
        </h3>
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 12 }}>
          {epData.topics.map((tp) => (
            <span key={tp.topic} className="badge">
              {tp.topic} ({tp.episode_count})
            </span>
          ))}
        </div>

        {epData.episodes.length === 0 ? (
          <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>No episodic segments generated yet.</p>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            {epData.episodes.map((ep) => (
              <div key={ep.episode_id} style={{ border: '1px solid var(--border)', borderRadius: 8, padding: 10, fontSize: '0.82rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <strong>{ep.title}</strong>
                  <span className="badge badge-muted">{ep.topic}</span>
                </div>
                <div style={{ marginTop: 4, color: 'var(--text-muted)' }}>{ep.summary}</div>
                <div style={{ marginTop: 4, fontSize: '0.74rem' }}>
                  Turns: {ep.turn_ids.length} · Linked Memories: {ep.memory_ids.length}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
