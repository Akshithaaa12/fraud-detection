import { useState, useEffect, useRef, useCallback } from 'react'
import { Activity, Zap, DollarSign, ShieldAlert, Play, Pause } from 'lucide-react'

/* ---- Risk gauge (semicircle SVG) ---- */
function RiskGauge({ score = 0 }) {
  const r = 80
  const circumference = Math.PI * r
  const offset = circumference * (1 - score)

  let color = '#22c55e'
  if (score >= 0.85) color = '#ef4444'
  else if (score >= 0.7) color = '#f97316'
  else if (score >= 0.5) color = '#f59e0b'
  else if (score >= 0.3) color = '#06b6d4'

  return (
    <div className="gauge-container">
      <svg className="gauge-svg" viewBox="0 0 200 120">
        {/* Track */}
        <path
          d="M 20 110 A 80 80 0 0 1 180 110"
          className="gauge-track"
        />
        {/* Fill */}
        <path
          d="M 20 110 A 80 80 0 0 1 180 110"
          className="gauge-fill"
          style={{
            stroke: color,
            strokeDasharray: circumference,
            strokeDashoffset: offset,
          }}
        />
        {/* Score label */}
        <text x="100" y="95" className="gauge-label" style={{ fill: color }}>
          {(score * 100).toFixed(1)}%
        </text>
        <text x="100" y="115" className="gauge-sublabel">
          Risk Score
        </text>
      </svg>
    </div>
  )
}

function randomFeatures(fraud = false) {
  const f = {}
  for (let i = 1; i <= 28; i++) {
    f[`V${i}`] = parseFloat(((Math.random() - 0.5) * (fraud ? 8 : 2)).toFixed(4))
  }
  f.Amount = fraud
    ? parseFloat((Math.random() * 2000 + 500).toFixed(2))
    : parseFloat((Math.random() * 200 + 5).toFixed(2))
  f.Time = parseFloat((Math.random() * 172800).toFixed(0))
  return f
}

export default function LiveMonitor({ transactions, analyzeTransaction, addTransaction, apiOnline }) {
  const [autoMode, setAutoMode] = useState(false)
  const [threshold, setThreshold] = useState(0.5)
  const [latestScore, setLatestScore] = useState(0)
  const intervalRef = useRef(null)

  const processTx = useCallback(async () => {
    const isFraud = Math.random() < 0.04  // ~4% fraud rate in demo
    const features = randomFeatures(isFraud)
    const result = await analyzeTransaction(features)
    addTransaction(features, result)
    setLatestScore(result.anomaly_score)
  }, [analyzeTransaction, addTransaction])

  useEffect(() => {
    if (autoMode) {
      processTx()
      intervalRef.current = setInterval(processTx, 3000)
    } else {
      clearInterval(intervalRef.current)
    }
    return () => clearInterval(intervalRef.current)
  }, [autoMode, processTx])

  const totalProcessed = transactions.length
  const fraudDetected = transactions.filter(t => t.is_fraud).length
  const amountBlocked = transactions
    .filter(t => t.is_fraud)
    .reduce((s, t) => s + t.amount, 0)

  return (
    <div className="fade-in">
      {/* Stats row */}
      <div className="stats-grid" style={{ gridTemplateColumns: 'repeat(4, 1fr)' }}>
        <div className="stat-card">
          <div className="stat-value blue">{totalProcessed}</div>
          <div className="stat-label">Total Processed</div>
        </div>
        <div className="stat-card">
          <div className="stat-value red">{fraudDetected}</div>
          <div className="stat-label">Fraud Detected</div>
        </div>
        <div className="stat-card">
          <div className="stat-value amber">${amountBlocked.toLocaleString(undefined, { maximumFractionDigits: 0 })}</div>
          <div className="stat-label">Amount Blocked</div>
        </div>
        <div className="stat-card">
          <div className="stat-value green">{totalProcessed > 0 ? ((1 - fraudDetected / totalProcessed) * 100).toFixed(1) : '100'}%</div>
          <div className="stat-label">Approval Rate</div>
        </div>
      </div>

      <div className="monitor-layout">
        {/* Main: table */}
        <div className="monitor-main">
          {/* Controls bar */}
          <div className="card" style={{ padding: '16px 20px', display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 20 }}>
            <div className="toggle-container">
              <div
                className={`toggle ${autoMode ? 'active' : ''}`}
                onClick={() => setAutoMode(!autoMode)}
              />
              <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                {autoMode ? <Play size={14} /> : <Pause size={14} />}
                {autoMode ? 'Auto-Sim ON' : 'Auto-Sim OFF'}
              </span>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 12, flex: 1, maxWidth: 300 }}>
              <span style={{ fontSize: 12, color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>Threshold</span>
              <input
                type="range"
                min="0.1"
                max="0.9"
                step="0.05"
                value={threshold}
                onChange={e => setThreshold(parseFloat(e.target.value))}
              />
              <span className="slider-value">{threshold.toFixed(2)}</span>
            </div>

            <button className="btn btn-primary btn-sm" onClick={processTx}>
              <Zap size={14} /> Process TX
            </button>
          </div>

          {/* Transaction table */}
          <div className="card" style={{ flex: 1, padding: 0, overflow: 'hidden' }}>
            <div className="table-wrapper" style={{ maxHeight: 'calc(100vh - 400px)', overflowY: 'auto' }}>
              <table>
                <thead>
                  <tr>
                    <th>TX ID</th>
                    <th>Amount</th>
                    <th>Risk %</th>
                    <th>Risk Level</th>
                    <th>Status</th>
                    <th>Time</th>
                  </tr>
                </thead>
                <tbody>
                  {transactions.length === 0 ? (
                    <tr>
                      <td colSpan={6} style={{ textAlign: 'center', padding: 40, color: 'var(--text-muted)' }}>
                        No transactions yet. Enable Auto-Sim or click "Process TX".
                      </td>
                    </tr>
                  ) : (
                    transactions.map((tx, i) => (
                      <tr key={tx.id + i} className={tx.is_fraud ? 'fraud-row' : ''}>
                        <td style={{ color: 'var(--accent-blue)', fontWeight: 600 }}>{tx.id}</td>
                        <td>${tx.amount.toLocaleString(undefined, { minimumFractionDigits: 2 })}</td>
                        <td style={{ color: tx.risk_score >= 0.5 ? 'var(--accent-red)' : 'var(--accent-green)', fontWeight: 600 }}>
                          {(tx.risk_score * 100).toFixed(1)}%
                        </td>
                        <td><span className={`risk-badge risk-${tx.risk_level}`}>{tx.risk_level}</span></td>
                        <td className={tx.is_fraud ? 'status-blocked' : 'status-approved'}>
                          {tx.status}
                        </td>
                        <td style={{ color: 'var(--text-muted)' }}>
                          {new Date(tx.timestamp).toLocaleTimeString()}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* Sidebar */}
        <div className="monitor-sidebar">
          <div className="card card-glow-blue">
            <div className="card-title"><Activity size={16} /> Latest Risk Score</div>
            <RiskGauge score={latestScore} />
          </div>

          <div className="card">
            <div className="card-title"><ShieldAlert size={16} /> Session Summary</div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>Fraud Rate</span>
                <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 600, color: 'var(--accent-red)' }}>
                  {totalProcessed > 0 ? ((fraudDetected / totalProcessed) * 100).toFixed(1) : '0.0'}%
                </span>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>Avg Risk Score</span>
                <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 600, color: 'var(--accent-amber)' }}>
                  {transactions.length > 0
                    ? (transactions.reduce((s, t) => s + t.risk_score, 0) / transactions.length * 100).toFixed(1)
                    : '0.0'}%
                </span>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>Threshold</span>
                <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 600, color: 'var(--accent-blue)' }}>
                  {(threshold * 100).toFixed(0)}%
                </span>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>API Status</span>
                <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 600, color: apiOnline ? 'var(--accent-green)' : 'var(--accent-red)' }}>
                  {apiOnline ? 'LIVE' : 'DEMO'}
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
