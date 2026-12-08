import React, { useEffect, useState } from 'react';
import { Search, Plus, Pin, Trash2, Dna } from 'lucide-react';
import { api } from '../api/client';

export default function VaultView({ userId, refreshTick, onActivity }) {
  const [memories, setMemories] = useState([]);
  const [query, setQuery] = useState('');
  const [typeFilter, setTypeFilter] = useState('');
  const [tierFilter, setTierFilter] = useState('');
  const [selectedDna, setSelectedDna] = useState(null);
  const [searchResults, setSearchResults] = useState(null);
  const [newContent, setNewContent] = useState('');
  const [newType, setNewType] = useState('semantic');
  const [newTier, setNewTier] = useState('L3');
  const [newRetention, setNewRetention] = useState('reinforced');
  const [newPinned, setNewPinned] = useState(false);

  async function loadMemories() {
    const res = await api.listMemories({
      user_id: userId,
      memory_type: typeFilter,
      storage_tier: tierFilter,
      q: query,
      include_inactive: true,
    });
    setMemories(res.items || []);
  }

  useEffect(() => {
    loadMemories().catch(() => {});
  }, [userId, typeFilter, tierFilter, refreshTick]);

  async function handleHybridSearch(e) {
    e.preventDefault();
    if (!query.trim()) {
      setSearchResults(null);
      return loadMemories();
    }
    const res = await api.searchMemories({
      user_id: userId,
      query: query.trim(),
      top_k: 10,
      include_historical: true,
    });
    setSearchResults(res);
  }

  async function handleCreate(e) {
    e.preventDefault();
    if (!newContent.trim()) return;
    await api.createMemory({
      user_id: userId,
      content: newContent.trim(),
      memory_type: newType,
      storage_tier: newTier,
      retention_policy: newRetention,
      pinned: newPinned,
    });
    setNewContent('');
    setNewPinned(false);
    await loadMemories();
    onActivity?.();
  }

  async function inspectDna(id) {
    const dna = await api.getMemory(id, userId);
    setSelectedDna(dna);
  }

  async function togglePin(mem) {
    await api.updateMemory(mem.memory_id, userId, { pinned: !mem.pinned });
    await loadMemories();
    if (selectedDna?.memory_id === mem.memory_id) {
      await inspectDna(mem.memory_id);
    }
    onActivity?.();
  }

  async function handleDelete(id) {
    await api.deleteMemory(id, userId);
    if (selectedDna?.memory_id === id) setSelectedDna(null);
    await loadMemories();
    onActivity?.();
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <form onSubmit={handleCreate} className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <h3 style={{ margin: 0, fontSize: '0.96rem' }}>Retain New Cognitive Memory</h3>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <input
            className="input"
            style={{ flex: 2, minWidth: 260 }}
            placeholder="Enter a fact, preference, procedure, goal, or event..."
            value={newContent}
            onChange={(e) => setNewContent(e.target.value)}
          />
          <select className="select input-inline" value={newType} onChange={(e) => setNewType(e.target.value)}>
            <option value="working">Working</option>
            <option value="episodic">Episodic</option>
            <option value="semantic">Semantic</option>
            <option value="procedural">Procedural</option>
            <option value="reflective">Reflective</option>
            <option value="profile">Profile</option>
          </select>
          <select className="select input-inline" value={newTier} onChange={(e) => setNewTier(e.target.value)}>
            <option value="L1">L1 Working</option>
            <option value="L2">L2 Short-Term</option>
            <option value="L3">L3 Long-Term</option>
            <option value="L4">L4 Consolidated</option>
          </select>
          <select className="select input-inline" value={newRetention} onChange={(e) => setNewRetention(e.target.value)}>
            <option value="reinforced">Reinforced</option>
            <option value="permanent">Permanent</option>
            <option value="temporary">Temporary</option>
            <option value="ephemeral">Ephemeral</option>
          </select>
          <label style={{ display: 'flex', alignItems: 'center', gap: 4, fontSize: '0.82rem' }}>
            <input type="checkbox" checked={newPinned} onChange={(e) => setNewPinned(e.target.checked)} />
            Pin
          </label>
          <button type="submit" className="btn btn-primary">
            <Plus size={14} /> Store Memory
          </button>
        </div>
      </form>

      <div className="split-workspace">
        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <form onSubmit={handleHybridSearch} style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <input
              className="input"
              style={{ flex: 1 }}
              placeholder="Hybrid search (Semantic + BM25 + Entity + KG)..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <select className="select input-inline" value={typeFilter} onChange={(e) => setTypeFilter(e.target.value)}>
              <option value="">All Types</option>
              <option value="working">Working</option>
              <option value="episodic">Episodic</option>
              <option value="semantic">Semantic</option>
              <option value="procedural">Procedural</option>
              <option value="reflective">Reflective</option>
              <option value="profile">Profile</option>
            </select>
            <select className="select input-inline" value={tierFilter} onChange={(e) => setTierFilter(e.target.value)}>
              <option value="">All Tiers</option>
              <option value="L1">L1</option>
              <option value="L2">L2</option>
              <option value="L3">L3</option>
              <option value="L4">L4</option>
            </select>
            <button type="submit" className="btn btn-primary">
              <Search size={14} /> Search
            </button>
            {searchResults && (
              <button
                type="button"
                className="btn"
                onClick={() => {
                  setSearchResults(null);
                  setQuery('');
                  loadMemories();
                }}
              >
                Clear
              </button>
            )}
          </form>

          {searchResults && (
            <div style={{ background: 'var(--primary-soft)', padding: 10, borderRadius: 8, fontSize: '0.82rem' }}>
              <strong>Hybrid Search ({searchResults.count} matches, {searchResults.tokens_used} tokens):</strong>
              {searchResults.items.map((it) => (
                <div key={it.memory_id} style={{ marginTop: 6, padding: 6, background: '#fff', borderRadius: 6 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                    <button type="button" className="btn btn-sm" onClick={() => inspectDna(it.memory_id)}>
                      <Dna size={12} /> {it.memory_id}
                    </button>
                    <span className="badge">RRF {it.rrf_score} · {it.channels.join('+')}</span>
                  </div>
                  <div style={{ marginTop: 4 }}>{it.content}</div>
                </div>
              ))}
            </div>
          )}

          <table className="table">
            <thead>
              <tr>
                <th>Content &amp; Entities</th>
                <th>Type / Tier</th>
                <th>DNA Scores</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {memories.map((m) => (
                <tr key={m.memory_id}>
                  <td>
                    <div style={{ fontWeight: 500 }}>{m.content}</div>
                    <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginTop: 3 }}>
                      <code>{m.memory_id}</code> · status: <strong>{m.status}</strong> · v{m.version}
                      {m.related_entities?.length > 0 && ` · entities: ${m.related_entities.join(', ')}`}
                    </div>
                  </td>
                  <td>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                      <span className="badge">{m.memory_type}</span>
                      <span className="badge badge-muted">{m.storage_tier} · {m.retention_policy}</span>
                    </div>
                  </td>
                  <td style={{ fontSize: '0.76rem' }}>
                    <div>Imp: {m.importance_score}</div>
                    <div>Conf: {m.confidence_score}</div>
                    <div>Fresh: {m.freshness_score}</div>
                  </td>
                  <td>
                    <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
                      <button type="button" className="btn btn-sm" onClick={() => inspectDna(m.memory_id)}>
                        <Dna size={12} /> DNA
                      </button>
                      <button
                        type="button"
                        className={`btn btn-sm ${m.pinned ? 'btn-primary' : ''}`}
                        onClick={() => togglePin(m)}
                      >
                        <Pin size={12} /> {m.pinned ? 'Pinned' : 'Pin'}
                      </button>
                      <button type="button" className="btn btn-sm btn-danger" onClick={() => handleDelete(m.memory_id)}>
                        <Trash2 size={12} />
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="card">
          <h3 style={{ margin: '0 0 10px', fontSize: '0.98rem', display: 'flex', alignItems: 'center', gap: 6 }}>
            <Dna size={16} color="#4338ca" /> Memory DNA Inspector
          </h3>
          {!selectedDna ? (
            <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>
              Select any memory record in the vault to inspect its full Memory DNA lineage, scores, validity window, and vector metadata.
            </p>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10, fontSize: '0.82rem' }}>
              <div><strong>Memory ID:</strong> <code>{selectedDna.memory_id}</code></div>
              <div><strong>Content:</strong> {selectedDna.content}</div>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                <span className="badge">{selectedDna.memory_type}</span>
                <span className="badge badge-muted">{selectedDna.storage_tier}</span>
                <span className="badge badge-muted">{selectedDna.retention_policy}</span>
                <span className="badge badge-muted">{selectedDna.access_scope}</span>
                <span className={`badge ${selectedDna.status === 'active' ? 'badge-success' : 'badge-warning'}`}>
                  {selectedDna.status}
                </span>
              </div>

              {['importance_score', 'confidence_score', 'freshness_score'].map((key) => (
                <div key={key}>
                  <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                    <span>{key.replace('_', ' ')}</span>
                    <strong>{selectedDna[key]}</strong>
                  </div>
                  <div className="progress-bar">
                    <div className="progress-fill" style={{ width: `${Math.round(selectedDna[key] * 100)}%` }} />
                  </div>
                </div>
              ))}

              <div><strong>User / Session:</strong> {selectedDna.user_id} / {selectedDna.session_id}</div>
              <div><strong>Version / Accesses:</strong> v{selectedDna.version} ({selectedDna.access_count} hits)</div>
              <div><strong>Valid From:</strong> {selectedDna.valid_from}</div>
              {selectedDna.valid_to && <div><strong>Valid To:</strong> {selectedDna.valid_to}</div>}
              {selectedDna.superseded_by_id && <div><strong>Superseded By:</strong> <code>{selectedDna.superseded_by_id}</code></div>}
              <div><strong>Sources:</strong> {(selectedDna.source_references || []).join(', ') || 'None'}</div>
              <div><strong>Entities:</strong> {(selectedDna.related_entities || []).join(', ') || 'None'}</div>
              <div><strong>Model Version:</strong> <code>{selectedDna.embedding_model_version}</code> ({selectedDna.embedding_dim}d)</div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
