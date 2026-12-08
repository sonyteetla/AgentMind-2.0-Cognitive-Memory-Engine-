import React, { useEffect, useState } from 'react';
import { UserCheck, Save } from 'lucide-react';
import { api } from '../api/client';

export default function TwinView({ userId, refreshTick, onActivity }) {
  const [twin, setTwin] = useState(null);
  const [displayName, setDisplayName] = useState('');
  const [notes, setNotes] = useState('');
  const [saved, setSaved] = useState('');

  useEffect(() => {
    api.getTwin(userId).then((res) => {
      setTwin(res);
      setDisplayName(res.display_name || '');
      setNotes(res.custom_notes || '');
    }).catch(() => {});
  }, [userId, refreshTick]);

  async function handleSave(e) {
    e.preventDefault();
    const updated = await api.updateTwin(userId, { display_name: displayName, custom_notes: notes });
    setTwin(updated);
    setSaved('Digital Twin profile updated.');
    onActivity?.();
  }

  if (!twin) return <div className="card">Loading Digital Twin...</div>;

  const ListBlock = ({ title, items, tone }) => (
    <div className="card">
      <h4 style={{ margin: '0 0 8px', fontSize: '0.9rem', display: 'flex', justifyContent: 'space-between' }}>
        {title}
        <span className={`badge ${tone || ''}`}>{items.length}</span>
      </h4>
      {items.length === 0 ? (
        <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>None recorded yet.</div>
      ) : (
        <ul style={{ margin: 0, paddingLeft: 18, fontSize: '0.83rem' }}>
          {items.map((it, i) => (
            <li key={i}>{it}</li>
          ))}
        </ul>
      )}
    </div>
  );

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <form onSubmit={handleSave} className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <h2 style={{ margin: 0, fontSize: '1.02rem', display: 'flex', alignItems: 'center', gap: 6 }}>
            <UserCheck size={17} color="#4338ca" /> Digital Twin &amp; Predictive Context Profile
          </h2>
          {twin.current_role && <span className="badge badge-success">Current Role: {twin.current_role}</span>}
        </div>
        <div className="grid-2">
          <div>
            <label style={{ fontSize: '0.78rem', fontWeight: 600 }}>Display Name</label>
            <input className="input" value={displayName} onChange={(e) => setDisplayName(e.target.value)} />
          </div>
          <div>
            <label style={{ fontSize: '0.78rem', fontWeight: 600 }}>Historical Roles</label>
            <div style={{ paddingTop: 8, fontSize: '0.85rem' }}>
              {twin.historical_roles.length > 0 ? twin.historical_roles.join(', ') : 'None'}
            </div>
          </div>
        </div>
        <div>
          <label style={{ fontSize: '0.78rem', fontWeight: 600 }}>Editable Twin Notes</label>
          <textarea className="textarea" rows={2} value={notes} onChange={(e) => setNotes(e.target.value)} />
        </div>
        <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
          <button type="submit" className="btn btn-primary btn-sm">
            <Save size={14} /> Save Profile
          </button>
          {saved && <span className="badge badge-success">{saved}</span>}
        </div>
      </form>

      <div className="grid-3">
        <ListBlock title="Confirmed Preferences" items={twin.confirmed_preferences} tone="badge-success" />
        <ListBlock title="Confirmed Goals" items={twin.confirmed_goals} tone="badge-success" />
        <ListBlock title="Confirmed Skills & Procedures" items={twin.confirmed_skills} tone="badge-success" />
      </div>

      <div className="grid-3">
        <ListBlock title="Active Projects / Working Context" items={twin.active_projects} />
        <ListBlock title="Key Architectural Decisions" items={twin.key_decisions} />
        <ListBlock title="Inferred & Predictive Focus (Non-Factual)" items={[...twin.inferred_interests, ...twin.predictive_focus_topics]} tone="badge-warning" />
      </div>
    </div>
  );
}
