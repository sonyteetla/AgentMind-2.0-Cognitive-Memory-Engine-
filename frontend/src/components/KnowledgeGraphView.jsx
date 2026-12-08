import React, { useEffect, useState } from 'react';
import { GitBranch, CheckCircle2 } from 'lucide-react';
import { api } from '../api/client';

export default function KnowledgeGraphView({ userId, refreshTick, onActivity }) {
  const [graph, setGraph] = useState({ entities: [], relations: [], contradictions: [] });
  const [includeHistorical, setIncludeHistorical] = useState(true);
  const [selectedEntity, setSelectedEntity] = useState(null);

  async function loadGraph() {
    const res = await api.getGraph(userId, includeHistorical);
    setGraph(res);
  }

  useEffect(() => {
    loadGraph().catch(() => {});
  }, [userId, includeHistorical, refreshTick]);

  async function handleResolve(cid) {
    await api.resolveContradiction(cid, userId);
    await loadGraph();
    onActivity?.();
  }

  // Deterministic circular/radial layout for SVG interactive graph visualization
  const width = 680;
  const height = 380;
  const cx = width / 2;
  const cy = height / 2;
  const entities = graph.entities.slice(0, 24);
  const positions = {};
  entities.forEach((ent, idx) => {
    if (ent.canonical_name.toLowerCase() === 'user') {
      positions[ent.entity_id] = { x: cx, y: cy };
    } else {
      const angle = (2 * Math.PI * idx) / Math.max(1, entities.length);
      const radius = idx % 2 === 0 ? 145 : 95;
      positions[ent.entity_id] = {
        x: cx + radius * Math.cos(angle),
        y: cy + radius * Math.sin(angle),
      };
    }
  });

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div className="card">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
          <div>
            <h2 style={{ margin: 0, fontSize: '1.02rem', display: 'flex', alignItems: 'center', gap: 6 }}>
              <GitBranch size={17} color="#4338ca" /> Interactive Temporal Knowledge Graph
            </h2>
            <p style={{ margin: '2px 0 0', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
              Solid indigo edges = current facts · Dashed amber edges = historical / superseded facts
            </p>
          </div>
          <label style={{ fontSize: '0.82rem', display: 'flex', alignItems: 'center', gap: 6 }}>
            <input
              type="checkbox"
              checked={includeHistorical}
              onChange={(e) => setIncludeHistorical(e.target.checked)}
            />
            Show Historical &amp; Superseded Facts
          </label>
        </div>

        <svg
          viewBox={`0 0 ${width} ${height}`}
          style={{ width: '100%', maxHeight: 400, background: '#f8fafc', borderRadius: 8, border: '1px solid var(--border)' }}
        >
          <defs>
            <marker id="arrow" markerWidth="8" markerHeight="8" refX="16" refY="3" orient="auto">
              <path d="M0,0 L0,6 L7,3 z" fill="#4338ca" />
            </marker>
            <marker id="arrow-hist" markerWidth="8" markerHeight="8" refX="16" refY="3" orient="auto">
              <path d="M0,0 L0,6 L7,3 z" fill="#d97706" />
            </marker>
          </defs>

          {graph.relations.map((rel) => {
            const p1 = positions[rel.subject_id];
            const p2 = positions[rel.object_id];
            if (!p1 || !p2) return null;
            const mx = (p1.x + p2.x) / 2;
            const my = (p1.y + p2.y) / 2;
            return (
              <g key={rel.relation_id}>
                <line
                  x1={p1.x}
                  y1={p1.y}
                  x2={p2.x}
                  y2={p2.y}
                  stroke={rel.is_current ? '#4338ca' : '#d97706'}
                  strokeWidth={rel.is_current ? 2 : 1.5}
                  strokeDasharray={rel.is_current ? undefined : '5,4'}
                  markerEnd={rel.is_current ? 'url(#arrow)' : 'url(#arrow-hist)'}
                />
                <text x={mx} y={my - 4} fontSize="10" textAnchor="middle" fill="#334155">
                  {rel.predicate}
                </text>
              </g>
            );
          })}

          {entities.map((ent) => {
            const p = positions[ent.entity_id];
            const isSel = selectedEntity?.entity_id === ent.entity_id;
            return (
              <g
                key={ent.entity_id}
                style={{ cursor: 'pointer' }}
                onClick={() => setSelectedEntity(ent)}
              >
                <circle
                  cx={p.x}
                  cy={p.y}
                  r={ent.canonical_name.toLowerCase() === 'user' ? 20 : 14}
                  fill={isSel ? '#0891b2' : ent.canonical_name.toLowerCase() === 'user' ? '#4338ca' : '#1e293b'}
                  stroke="#fff"
                  strokeWidth="2"
                />
                <text x={p.x} y={p.y + 27} fontSize="11" fontWeight="600" textAnchor="middle" fill="#0f172a">
                  {ent.canonical_name}
                </text>
              </g>
            );
          })}
        </svg>

        {selectedEntity && (
          <div style={{ marginTop: 10, padding: 10, background: 'var(--primary-soft)', borderRadius: 8, fontSize: '0.82rem' }}>
            <strong>Selected Entity:</strong> {selectedEntity.canonical_name} ({selectedEntity.entity_type}) ·
            Mentions: {selectedEntity.mention_count} · Aliases: {selectedEntity.aliases.join(', ')}
          </div>
        )}
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 style={{ margin: '0 0 10px', fontSize: '0.96rem' }}>
            Temporal Relations ({graph.relations.length})
          </h3>
          <table className="table">
            <thead>
              <tr>
                <th>Fact (SPO)</th>
                <th>State</th>
                <th>Confidence</th>
              </tr>
            </thead>
            <tbody>
              {graph.relations.map((r) => (
                <tr key={r.relation_id}>
                  <td>
                    <div><strong>{r.subject_name}</strong> → {r.predicate} → <strong>{r.object_name}</strong></div>
                    <div style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>
                      valid_from: {r.valid_from?.slice(0, 19)} {r.valid_to ? `| valid_to: ${r.valid_to.slice(0, 19)}` : ''}
                    </div>
                  </td>
                  <td>
                    <span className={`badge ${r.is_current ? 'badge-success' : 'badge-warning'}`}>
                      {r.is_current ? 'Current' : 'Superseded'}
                    </span>
                  </td>
                  <td>{r.confidence}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="card">
          <h3 style={{ margin: '0 0 10px', fontSize: '0.96rem' }}>
            Contradiction Log ({graph.contradictions.length})
          </h3>
          {graph.contradictions.length === 0 ? (
            <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>No contradictions detected yet.</p>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {graph.contradictions.map((c) => (
                <div key={c.contradiction_id} style={{ border: '1px solid var(--border)', padding: 10, borderRadius: 8, fontSize: '0.8rem' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                    <strong>{c.subject_name} · {c.predicate}</strong>
                    <span className="badge badge-warning">{c.resolution_status}</span>
                  </div>
                  <div style={{ color: 'var(--danger)' }}>Old: {c.old_fact_text}</div>
                  <div style={{ color: 'var(--success)' }}>New: {c.new_fact_text}</div>
                  {c.resolution_status !== 'resolved' && (
                    <button
                      type="button"
                      className="btn btn-sm"
                      style={{ marginTop: 6 }}
                      onClick={() => handleResolve(c.contradiction_id)}
                    >
                      <CheckCircle2 size={12} /> Mark Verified
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
