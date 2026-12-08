import React, { useEffect, useState } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  LineChart,
  Line,
  CartesianGrid,
} from 'recharts';
import { Play } from 'lucide-react';
import { api } from '../api/client';

const COLORS = ['#4338ca', '#0891b2', '#059669', '#d97706', '#dc2626', '#7c3aed'];

export default function AnalyticsView({ userId, refreshTick }) {
  const [data, setData] = useState(null);
  const [bench, setBench] = useState(null);
  const [runningBench, setRunningBench] = useState(false);

  useEffect(() => {
    api.getAnalytics(userId).then(setData).catch(() => {});
    api.getLatestBenchmark().then(setBench).catch(() => {});
  }, [userId, refreshTick]);

  async function handleRunBenchmarks() {
    setRunningBench(true);
    try {
      const res = await api.runBenchmarks();
      setBench(res);
    } finally {
      setRunningBench(false);
    }
  }

  if (!data) return <div className="card">Loading enterprise analytics...</div>;
  const s = data.summary;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div className="grid-4">
        <div className="kpi-card">
          <div className="kpi-label">Active Cognitive Memories</div>
          <div className="kpi-value">{s.total_active_memories}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Retrieval Success Rate</div>
          <div className="kpi-value">{(s.retrieval_success_rate * 100).toFixed(1)}%</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Avg / P95 Latency</div>
          <div className="kpi-value">
            {s.avg_latency_ms} / {s.p95_latency_ms} ms
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">KG Entities / Relations</div>
          <div className="kpi-value">
            {s.kg_entities} / {s.kg_relations}
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 style={{ margin: '0 0 12px', fontSize: '0.95rem' }}>Cognitive Memory Types</h3>
          <div style={{ height: 240 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.memory_types}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="name" />
                <YAxis allowDecimals={false} />
                <Tooltip />
                <Bar dataKey="value" fill="#4338ca" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <h3 style={{ margin: '0 0 12px', fontSize: '0.95rem' }}>Routing Status Distribution</h3>
          <div style={{ height: 240 }}>
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie data={data.routing_distribution} dataKey="value" nameKey="name" outerRadius={85} label>
                  {data.routing_distribution.map((_, idx) => (
                    <Cell key={idx} fill={COLORS[idx % COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 style={{ margin: '0 0 12px', fontSize: '0.95rem' }}>Retrieval Channel Utilization</h3>
          <div style={{ height: 220 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.channel_usage}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="name" />
                <YAxis allowDecimals={false} />
                <Tooltip />
                <Bar dataKey="value" fill="#0891b2" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <h3 style={{ margin: '0 0 12px', fontSize: '0.95rem' }}>Turn Latency &amp; Context Tokens</h3>
          <div style={{ height: 220 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.latency_series}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="turn" />
                <YAxis />
                <Tooltip />
                <Line type="monotone" dataKey="latency_ms" stroke="#4338ca" strokeWidth={2} name="Latency (ms)" />
                <Line type="monotone" dataKey="tokens" stroke="#059669" strokeWidth={2} name="Tokens" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="card">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
          <div>
            <h3 style={{ margin: 0, fontSize: '0.98rem' }}>Evaluation Benchmark Harness (Reproducible Live Run)</h3>
            <p style={{ margin: '2px 0 0', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
              Compares No Memory vs Basic Vector Memory vs Hybrid Retrieval vs Full AgentMind Cognitive Architecture
            </p>
          </div>
          <button type="button" className="btn btn-primary" onClick={handleRunBenchmarks} disabled={runningBench}>
            <Play size={14} />
            {runningBench ? 'Running Benchmark...' : 'Run Live Benchmark'}
          </button>
        </div>

        {bench?.comparisons?.length > 0 ? (
          <table className="table">
            <thead>
              <tr>
                <th>Architecture</th>
                <th>Precision</th>
                <th>Recall@5</th>
                <th>Answer Grounding</th>
                <th>Avg Latency (ms)</th>
                <th>Avg Tokens</th>
              </tr>
            </thead>
            <tbody>
              {bench.comparisons.map((row) => (
                <tr key={row.system_name}>
                  <td><strong>{row.system_name}</strong></td>
                  <td>{row.retrieval_precision}</td>
                  <td>{row.recall_at_5}</td>
                  <td>{row.answer_grounding}</td>
                  <td>{row.avg_latency_ms}</td>
                  <td>{row.avg_context_tokens}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <div style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
            Click &ldquo;Run Live Benchmark&rdquo; to execute the 4-baseline evaluation suite and measure real precision, Recall@5, grounding, and latency.
          </div>
        )}
      </div>
    </div>
  );
}
