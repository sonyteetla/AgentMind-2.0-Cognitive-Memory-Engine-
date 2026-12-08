import React, { useEffect, useState } from 'react';
import {
  Brain,
  MessageSquare,
  BarChart3,
  Database,
  GitBranch,
  History,
  Activity,
  Workflow,
  UserCheck,
  Lightbulb,
  Settings,
} from 'lucide-react';
import { api } from './api/client';
import WorkspaceView from './components/WorkspaceView';
import AnalyticsView from './components/AnalyticsView';
import VaultView from './components/VaultView';
import KnowledgeGraphView from './components/KnowledgeGraphView';
import HistoryView from './components/HistoryView';
import HealthView from './components/HealthView';
import WorkflowView from './components/WorkflowView';
import TwinView from './components/TwinView';
import ReflectionView from './components/ReflectionView';
import SettingsView from './components/SettingsView';

const TABS = [
  { id: 'workspace', label: 'AI Workspace & XAI', icon: MessageSquare },
  { id: 'analytics', label: 'Enterprise Analytics', icon: BarChart3 },
  { id: 'vault', label: 'Memory Vault & DNA', icon: Database },
  { id: 'graph', label: 'Knowledge Graph', icon: GitBranch },
  { id: 'history', label: 'Conversations & Episodes', icon: History },
  { id: 'health', label: 'Memory Health', icon: Activity },
  { id: 'workflows', label: 'Workflow Execution', icon: Workflow },
  { id: 'twin', label: 'Digital Twin', icon: UserCheck },
  { id: 'reflection', label: 'Reflection & Feedback', icon: Lightbulb },
  { id: 'settings', label: 'Settings & Audit', icon: Settings },
];

export default function App() {
  const [activeTab, setActiveTab] = useState('workspace');
  const [userId, setUserId] = useState('default_user');
  const [sessionId, setSessionId] = useState('session_1');
  const [status, setStatus] = useState(null);
  const [refreshTick, setRefreshTick] = useState(0);

  useEffect(() => {
    api.health().then(setStatus).catch(() => setStatus({ status: 'offline' }));
  }, []);

  const bump = () => setRefreshTick((n) => n + 1);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <h1>
            <Brain size={20} color="#818cf8" /> AgentMind
          </h1>
          <p>Agentic Cognitive Memory Engine v2.0</p>
        </div>

        <nav className="nav-list">
          {TABS.map((tab) => {
            const Icon = tab.icon;
            return (
              <button
                key={tab.id}
                type="button"
                className={`nav-item ${activeTab === tab.id ? 'active' : ''}`}
                onClick={() => setActiveTab(tab.id)}
              >
                <Icon size={16} />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>

        <div style={{ fontSize: '0.73rem', color: '#94a3b8', borderTop: '1px solid rgba(255,255,255,0.1)', paddingTop: 10 }}>
          Backend: {status?.status === 'ok' ? status.storage_backend : 'connecting...'}
          <br />
          Embedder: {status?.embedding_backend || '-'}
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div>
            <strong style={{ fontSize: '1rem' }}>
              {TABS.find((t) => t.id === activeTab)?.label}
            </strong>
          </div>

          <div className="topbar-controls">
            <label style={{ fontSize: '0.8rem', display: 'flex', alignItems: 'center', gap: 6 }}>
              User ID:
              <input
                className="input input-inline"
                value={userId}
                onChange={(e) => setUserId(e.target.value || 'default_user')}
              />
            </label>
            <label style={{ fontSize: '0.8rem', display: 'flex', alignItems: 'center', gap: 6 }}>
              Session:
              <input
                className="input input-inline"
                value={sessionId}
                onChange={(e) => setSessionId(e.target.value || 'session_1')}
              />
            </label>
            <span className={`badge ${status?.status === 'ok' ? 'badge-success' : 'badge-danger'}`}>
              {status?.status === 'ok' ? 'Engine Online' : 'Offline'}
            </span>
          </div>
        </header>

        <main className="content">
          {activeTab === 'workspace' && <WorkspaceView userId={userId} sessionId={sessionId} onActivity={bump} />}
          {activeTab === 'analytics' && <AnalyticsView userId={userId} refreshTick={refreshTick} />}
          {activeTab === 'vault' && <VaultView userId={userId} refreshTick={refreshTick} onActivity={bump} />}
          {activeTab === 'graph' && <KnowledgeGraphView userId={userId} refreshTick={refreshTick} onActivity={bump} />}
          {activeTab === 'history' && <HistoryView userId={userId} refreshTick={refreshTick} />}
          {activeTab === 'health' && <HealthView userId={userId} refreshTick={refreshTick} onActivity={bump} />}
          {activeTab === 'workflows' && <WorkflowView userId={userId} refreshTick={refreshTick} />}
          {activeTab === 'twin' && <TwinView userId={userId} refreshTick={refreshTick} onActivity={bump} />}
          {activeTab === 'reflection' && <ReflectionView userId={userId} refreshTick={refreshTick} onActivity={bump} />}
          {activeTab === 'settings' && <SettingsView userId={userId} refreshTick={refreshTick} onActivity={bump} />}
        </main>
      </div>
    </div>
  );
}
