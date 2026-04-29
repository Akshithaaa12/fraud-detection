import { useState, useEffect } from 'react'
import { Database, TrendingUp, CheckCircle, AlertCircle, RefreshCw, Layers } from 'lucide-react'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Cell, RadarChart, Radar, PolarGrid,
  PolarAngleAxis, PolarRadiusAxis, Legend,
} from 'recharts'

const API = 'http://localhost:8000'

const DATASET_LABELS = {
  ieee_cis: 'IEEE-CIS',
  paysim:   'PaySim',
  banksim:  'BankSim',
}

const FEATURE_LABELS = {
  transaction_velocity_1hr:  'Velocity 1hr',
  transaction_velocity_24hr: 'Velocity 24hr',
  amount_deviation:          'Amt Deviation',
  device_change_flag:        'Device Change',
  time_of_day_anomaly:       'Time Anomaly',
  new_payee_flag:            'New Payee',
  round_amount_flag:         'Round Amount',
  failed_txn_rate_7d:        'Failed Rate 7d',
}

const DS_COLORS = {
  ieee_cis: '#3b82f6',
  paysim:   '#a855f7',
  banksim:  '#06b6d4',
}

function CustomTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  return (
    <div className="custom-tooltip">
      <div className="label">{label}</div>
      {payload.map((p, i) => (
        <div key={i} className="value" style={{ color: p.color }}>
          {p.name}: {typeof p.value === 'number' ? p.value.toFixed(4) : p.value}
        </div>
      ))}
    </div>
  )
}

/* -------- Skeleton loader -------- */
function Skeleton({ height = 20, width = '100%', style = {} }) {
  return (
    <div
      style={{
        height, width,
        background: 'linear-gradient(90deg, rgba(255,255,255,0.04) 25%, rgba(255,255,255,0.09) 50%, rgba(255,255,255,0.04) 75%)',
        backgroundSize: '200% 100%',
        animation: 'shimmer 1.5s infinite',
        borderRadius: 6,
        ...style,
      }}
    />
  )
}

/* -------- Dataset summary card -------- */
function DatasetCard({ ds }) {
  const fraudRate = ds.total_rows > 0
    ? ((ds.fraud_rows / ds.total_rows) * 100).toFixed(2)
    : '0.00'
  const color = DS_COLORS[ds.dataset] || '#3b82f6'

  return (
    <div className="card" style={{ borderTop: `3px solid ${color}` }}>
      <div className="card-title" style={{ color }}>
        <Database size={15} />
        {DATASET_LABELS[ds.dataset] || ds.dataset}
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14, marginTop: 10 }}>
        <div>
          <div style={{ fontSize: 22, fontWeight: 700, color: 'var(--text-primary)' }}>
            {ds.total_rows.toLocaleString()}
          </div>
          <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>Rows Processed</div>
        </div>
        <div>
          <div style={{ fontSize: 22, fontWeight: 700, color: 'var(--accent-red)' }}>
            {fraudRate}%
          </div>
          <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>Fraud Rate</div>
        </div>
        <div>
          <div style={{ fontSize: 22, fontWeight: 700, color: 'var(--accent-green)' }}>
            {ds.features_present.length}
          </div>
          <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>Behavioral Features</div>
        </div>
        <div>
          <div style={{ fontSize: 22, fontWeight: 700, color: 'var(--accent-amber)' }}>
            {ds.selected_features.length}
          </div>
          <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>Selected Features</div>
        </div>
      </div>

      {/* Feature chips */}
      <div style={{ marginTop: 14, display: 'flex', flexWrap: 'wrap', gap: 6 }}>
        {ds.features_present.map(f => (
          <span
            key={f}
            style={{
              fontSize: 10, padding: '3px 8px', borderRadius: 20,
              background: `${color}22`, color,
              border: `1px solid ${color}44`, fontFamily: 'var(--font-mono)',
            }}
          >
            {FEATURE_LABELS[f] || f}
          </span>
        ))}
      </div>
    </div>
  )
}

/* -------- Feature lift chart (fraud mean – legit mean) -------- */
function LiftChart({ ds }) {
  const color = DS_COLORS[ds.dataset] || '#3b82f6'
  const data = ds.feature_stats.map(s => ({
    name: FEATURE_LABELS[s.feature] || s.feature,
    lift: s.lift,
    fraud: s.fraud_mean,
    legit: s.legit_mean,
  }))

  return (
    <div className="chart-card">
      <div className="chart-title">
        Fraud vs Legit — {DATASET_LABELS[ds.dataset]}
        <span style={{ fontSize: 10, color: 'var(--text-muted)', marginLeft: 8 }}>
          (fraud mean − legit mean per feature)
        </span>
      </div>
      <ResponsiveContainer width="100%" height={240}>
        <BarChart data={data} layout="vertical" margin={{ left: 100, right: 20 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" horizontal={false} />
          <XAxis type="number" tick={{ fontSize: 10 }} />
          <YAxis type="category" dataKey="name" tick={{ fontSize: 11 }} width={100} />
          <Tooltip content={<CustomTooltip />} />
          <Bar dataKey="fraud" name="Fraud Mean" fill={`#ef4444`} radius={[0, 4, 4, 0]} barSize={9} />
          <Bar dataKey="legit" name="Legit Mean" fill={color} radius={[0, 4, 4, 0]} barSize={9} opacity={0.65} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

/* -------- Radar: feature importance across 3 datasets -------- */
function RadarComparison({ datasets }) {
  const dsKeys = Object.keys(datasets)
  // Normalise each feature's fraud_mean to 0-1 across datasets for radar readability
  const allFeatures = [...new Set(
    dsKeys.flatMap(k => datasets[k].feature_stats.map(s => s.feature))
  )]

  const radarData = allFeatures.map(feat => {
    const row = { feature: FEATURE_LABELS[feat] || feat }
    dsKeys.forEach(k => {
      const s = datasets[k].feature_stats.find(x => x.feature === feat)
      row[k] = s ? Math.abs(s.lift).toFixed(4) : 0
    })
    return row
  })

  return (
    <div className="chart-card">
      <div className="chart-title">Feature Lift Radar — All Datasets</div>
      <ResponsiveContainer width="100%" height={280}>
        <RadarChart data={radarData}>
          <PolarGrid stroke="rgba(255,255,255,0.08)" />
          <PolarAngleAxis dataKey="feature" tick={{ fontSize: 10 }} />
          <PolarRadiusAxis tick={{ fontSize: 9 }} />
          {dsKeys.map(k => (
            <Radar
              key={k}
              name={DATASET_LABELS[k]}
              dataKey={k}
              stroke={DS_COLORS[k]}
              fill={DS_COLORS[k]}
              fillOpacity={0.15}
              strokeWidth={2}
            />
          ))}
          <Legend
            iconType="circle"
            iconSize={8}
            formatter={v => <span style={{ color: 'var(--text-secondary)', fontSize: 12 }}>{DATASET_LABELS[v] || v}</span>}
          />
          <Tooltip content={<CustomTooltip />} />
        </RadarChart>
      </ResponsiveContainer>
    </div>
  )
}

/* -------- Selected features table -------- */
function SelectedFeaturesTable({ ds }) {
  const behavioral = new Set([
    'transaction_velocity_1hr','transaction_velocity_24hr','amount_deviation',
    'device_change_flag','time_of_day_anomaly','new_payee_flag',
    'round_amount_flag','failed_txn_rate_7d',
  ])
  return (
    <div className="chart-card">
      <div className="chart-title">
        <Layers size={14} /> Selected Features — {DATASET_LABELS[ds.dataset]}
      </div>
      <div className="table-wrapper" style={{ maxHeight: 220, overflowY: 'auto' }}>
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Feature</th>
              <th>Type</th>
            </tr>
          </thead>
          <tbody>
            {ds.selected_features.map((f, i) => (
              <tr key={f}>
                <td style={{ color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', fontSize: 11 }}>{i + 1}</td>
                <td style={{ fontFamily: 'var(--font-mono)', fontSize: 12 }}>{f}</td>
                <td>
                  {behavioral.has(f)
                    ? <span style={{ fontSize: 10, padding: '2px 8px', borderRadius: 10, background: '#a855f722', color: '#a855f7', border: '1px solid #a855f744' }}>Behavioral</span>
                    : <span style={{ fontSize: 10, padding: '2px 8px', borderRadius: 10, background: '#3b82f622', color: '#3b82f6', border: '1px solid #3b82f644' }}>Original</span>
                  }
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

/* ======================================================================
   Main component
====================================================================== */
export default function PipelineInsights() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [activeDs, setActiveDs] = useState(null)

  const fetchStats = async () => {
    setLoading(true)
    setError(null)
    try {
      const r = await fetch(`${API}/pipeline-stats`)
      if (!r.ok) throw new Error(await r.text())
      const json = await r.json()
      setData(json.datasets)
      setActiveDs(Object.keys(json.datasets)[0] || null)
    } catch (e) {
      setError(e.message || 'Failed to load pipeline stats')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { fetchStats() }, [])

  /* ---- Loading skeleton ---- */
  if (loading) return (
    <div className="fade-in" style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 16 }}>
        {[0,1,2].map(i => (
          <div key={i} className="card" style={{ gap: 12, display: 'flex', flexDirection: 'column' }}>
            <Skeleton height={16} width="60%" />
            <Skeleton height={40} />
            <Skeleton height={14} />
          </div>
        ))}
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
        <div className="chart-card"><Skeleton height={240} /></div>
        <div className="chart-card"><Skeleton height={240} /></div>
      </div>
    </div>
  )

  /* ---- Error state ---- */
  if (error) return (
    <div className="placeholder fade-in">
      <div className="placeholder-icon"><AlertCircle size={28} style={{ color: 'var(--accent-red)' }} /></div>
      <h3>Pipeline Output Not Found</h3>
      <p style={{ maxWidth: 420, textAlign: 'center' }}>
        {error.includes('No pipeline output')
          ? 'Run the pipeline first: python -m pipeline.run_data_pipeline --skip-profile'
          : `Backend error: ${error}`}
      </p>
      <button className="btn btn-primary" style={{ marginTop: 16 }} onClick={fetchStats}>
        <RefreshCw size={14} /> Retry
      </button>
    </div>
  )

  if (!data || Object.keys(data).length === 0) return (
    <div className="placeholder fade-in">
      <div className="placeholder-icon"><Database size={28} style={{ color: 'var(--accent-blue)' }} /></div>
      <h3>No Pipeline Data</h3>
      <p>Run the pipeline to generate behavioral feature statistics.</p>
    </div>
  )

  const dsKeys = Object.keys(data)
  const activeData = activeDs ? data[activeDs] : null
  const totalRows  = dsKeys.reduce((s, k) => s + data[k].total_rows, 0)
  const totalFraud = dsKeys.reduce((s, k) => s + data[k].fraud_rows, 0)
  const totalFeats = dsKeys.reduce((s, k) => s + data[k].features_present.length, 0)

  return (
    <div className="fade-in" style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>

      {/* ---- Top summary strip ---- */}
      <div className="stats-grid" style={{ gridTemplateColumns: 'repeat(4, 1fr)' }}>
        <div className="stat-card">
          <div className="stat-value blue">{totalRows.toLocaleString()}</div>
          <div className="stat-label">Total Rows Processed</div>
        </div>
        <div className="stat-card">
          <div className="stat-value red">{totalFraud.toLocaleString()}</div>
          <div className="stat-label">Fraud Samples</div>
        </div>
        <div className="stat-card">
          <div className="stat-value purple">{dsKeys.length}</div>
          <div className="stat-label">Datasets</div>
        </div>
        <div className="stat-card">
          <div className="stat-value green">{Math.round(totalFeats / dsKeys.length)}</div>
          <div className="stat-label">Avg Behavioral Features</div>
        </div>
      </div>

      {/* ---- Dataset overview cards ---- */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 16 }}>
        {dsKeys.map(k => <DatasetCard key={k} ds={data[k]} />)}
      </div>

      {/* ---- Radar chart (cross-dataset) ---- */}
      {dsKeys.length > 1 && (
        <RadarComparison datasets={data} />
      )}

      {/* ---- Dataset selector tabs ---- */}
      <div style={{ display: 'flex', gap: 8, borderBottom: '1px solid var(--border)', paddingBottom: 4 }}>
        {dsKeys.map(k => (
          <button
            key={k}
            className={`tab-btn ${activeDs === k ? 'active' : ''}`}
            style={{ fontSize: 12 }}
            onClick={() => setActiveDs(k)}
          >
            <span style={{ display: 'inline-block', width: 8, height: 8, borderRadius: '50%', background: DS_COLORS[k], marginRight: 6 }} />
            {DATASET_LABELS[k]}
          </button>
        ))}
      </div>

      {/* ---- Per-dataset charts ---- */}
      {activeData && (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
          <LiftChart ds={activeData} />
          <SelectedFeaturesTable ds={activeData} />
        </div>
      )}

      {/* ---- Refresh button ---- */}
      <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
        <button className="btn btn-secondary btn-sm" onClick={fetchStats}>
          <RefreshCw size={13} /> Refresh Data
        </button>
      </div>

    </div>
  )
}
