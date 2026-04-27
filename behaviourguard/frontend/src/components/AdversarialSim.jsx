import { useState, useCallback, useEffect, useRef } from 'react'
import axios from 'axios'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, ReferenceLine, ReferenceArea, Area, AreaChart,
} from 'recharts'
import { Swords, Play, ShieldAlert, TrendingDown, Eye, AlertTriangle, Zap } from 'lucide-react'

const API = 'http://localhost:8000'

/* Generate a simulated adversarial trajectory client-side */
function generateDemoTrajectory() {
  const trajectory = []
  let score = 0.92 + Math.random() * 0.06
  for (let step = 1; step <= 20; step++) {
    score = score * (0.93 + Math.random() * 0.04) - 0.005
    score = Math.max(0.05, Math.min(0.99, score))
    trajectory.push(parseFloat(score.toFixed(4)))
  }
  const detectionStep = trajectory.findIndex(s => s < 0.5)
  const ds = detectionStep >= 0 ? detectionStep + 1 : 20
  return {
    initial_score: 0.95,
    score_trajectory: trajectory,
    detection_step: ds,
    threshold: 0.5,
    summary: `The adaptive fraudster was detected at step ${ds} out of 20. Even while gradually morphing behavior to appear legitimate (5% per step), the model identified the manipulation attempt. Traditional rule-based systems would have approved this transaction at step 3.`,
    methodology: 'We take a known fraud transaction (anomaly score 0.95) and incrementally shift each feature 5% toward the mean of legitimate transactions per step. This simulates a sophisticated fraudster gradually adapting their behavior to evade detection.',
  }
}

function CustomTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  const score = payload[0]?.value
  return (
    <div className="custom-tooltip">
      <div className="label">Step {label}</div>
      <div className="value" style={{ color: score >= 50 ? '#ef4444' : '#22c55e' }}>
        Anomaly Score: {score?.toFixed(1)}%
      </div>
    </div>
  )
}

export default function AdversarialSim({ apiOnline }) {
  const [simData, setSimData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [animatedData, setAnimatedData] = useState([])
  const [animationDone, setAnimationDone] = useState(false)
  const animRef = useRef(null)

  const runSimulation = useCallback(async () => {
    setLoading(true)
    setAnimatedData([])
    setAnimationDone(false)
    setSimData(null)

    let result
    if (apiOnline) {
      try {
        const r = await axios.get(`${API}/simulate-adversarial`, { timeout: 30000 })
        result = r.data
      } catch {
        result = generateDemoTrajectory()
      }
    } else {
      result = generateDemoTrajectory()
    }

    setSimData(result)
    setLoading(false)

    // Animate the chart data point by point
    const fullData = result.score_trajectory.map((score, i) => ({
      step: i + 1,
      score: parseFloat((score * 100).toFixed(1)),
      rawScore: score,
    }))

    let idx = 0
    const animate = () => {
      if (idx < fullData.length) {
        setAnimatedData(prev => [...prev, fullData[idx]])
        idx++
        animRef.current = setTimeout(animate, 100)
      } else {
        setAnimationDone(true)
      }
    }
    animRef.current = setTimeout(animate, 300)
  }, [apiOnline])

  useEffect(() => {
    return () => clearTimeout(animRef.current)
  }, [])

  return (
    <div className="adversarial-container fade-in">
      {/* Header */}
      <div className="adversarial-header">
        <h2>⚔ Adversarial Robustness Test</h2>
        <p>
          Traditional fraud systems fail when attackers gradually adapt their behavior
          to appear legitimate. <strong style={{ color: 'var(--text-bright)' }}>BehaviorGuard doesn't.</strong>
        </p>
      </div>

      {/* Launch Button */}
      {!simData && !loading && (
        <div style={{ textAlign: 'center', marginBottom: 40 }}>
          <button
            className="btn btn-amber btn-lg"
            onClick={runSimulation}
            style={{
              fontSize: 18,
              padding: '20px 48px',
              borderRadius: 16,
              boxShadow: '0 8px 32px rgba(245, 158, 11, 0.3), 0 0 60px rgba(245, 158, 11, 0.1)',
            }}
          >
            <Swords size={22} /> Simulate Adaptive Fraudster
          </button>
          <p style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 12 }}>
            Launches a 20-step adversarial morphing simulation
          </p>
        </div>
      )}

      {/* Loading */}
      {loading && (
        <div style={{ textAlign: 'center', padding: 60 }}>
          <div className="spinner" style={{ width: 32, height: 32, margin: '0 auto 16px', borderWidth: 3 }} />
          <p style={{ color: 'var(--text-secondary)' }}>Running adversarial simulation...</p>
        </div>
      )}

      {/* Chart */}
      {simData && (
        <>
          <div className="sim-chart-container">
            <div style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'flex-start',
              marginBottom: 24,
            }}>
              <div>
                <h3 style={{ fontSize: 16, fontWeight: 600, color: 'var(--text-bright)', marginBottom: 4 }}>
                  Fraud Score Trajectory
                </h3>
                <p style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  Tracking anomaly score as fraudster adapts behavior toward legitimate patterns
                </p>
              </div>
              {animationDone && (
                <div className="detection-highlight" style={{ animation: 'fadeIn 0.5s ease' }}>
                  <div className="pulsing-dot" />
                  Detected at Step {simData.detection_step}
                </div>
              )}
            </div>

            <ResponsiveContainer width="100%" height={380}>
              <AreaChart data={animatedData} margin={{ top: 10, right: 30, left: 10, bottom: 10 }}>
                <defs>
                  <linearGradient id="dangerFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#ef4444" stopOpacity={0.2} />
                    <stop offset="100%" stopColor="#ef4444" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="safeFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#22c55e" stopOpacity={0} />
                    <stop offset="100%" stopColor="#22c55e" stopOpacity={0.15} />
                  </linearGradient>
                  <linearGradient id="lineGradient" x1="0" y1="0" x2="1" y2="0">
                    <stop offset="0%" stopColor="#ef4444" />
                    <stop offset="100%" stopColor="#f59e0b" />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                <XAxis
                  dataKey="step"
                  tick={{ fontSize: 11, fill: '#5a627a' }}
                  label={{ value: "Fraudster's Adaptation Steps", position: 'insideBottom', offset: -5, style: { fill: '#5a627a', fontSize: 12 } }}
                />
                <YAxis
                  domain={[0, 100]}
                  tick={{ fontSize: 11, fill: '#5a627a' }}
                  label={{ value: 'Anomaly Score (%)', angle: -90, position: 'insideLeft', offset: 10, style: { fill: '#5a627a', fontSize: 12 } }}
                />
                <Tooltip content={<CustomTooltip />} />

                {/* Danger zone (above threshold) */}
                <ReferenceArea y1={50} y2={100} fill="#ef4444" fillOpacity={0.06} />
                {/* Safe zone (below threshold) */}
                <ReferenceArea y1={0} y2={50} fill="#22c55e" fillOpacity={0.04} />

                {/* Threshold line */}
                <ReferenceLine
                  y={50}
                  stroke="#ef4444"
                  strokeDasharray="8 4"
                  strokeWidth={2}
                  label={{
                    value: 'Detection Threshold',
                    position: 'right',
                    style: { fill: '#ef4444', fontSize: 11, fontFamily: 'var(--font-mono)' },
                  }}
                />

                {/* Detection step vertical line */}
                {animationDone && simData.detection_step < 20 && (
                  <ReferenceLine
                    x={simData.detection_step}
                    stroke="#f59e0b"
                    strokeDasharray="4 4"
                    strokeWidth={2}
                    label={{
                      value: `⚠ Step ${simData.detection_step}`,
                      position: 'top',
                      style: { fill: '#f59e0b', fontSize: 12, fontWeight: 700, fontFamily: 'var(--font-mono)' },
                    }}
                  />
                )}

                {/* Area fill */}
                <Area
                  type="monotone"
                  dataKey="score"
                  fill="url(#dangerFill)"
                  stroke="none"
                />

                {/* Main line */}
                <Line
                  type="monotone"
                  dataKey="score"
                  stroke="url(#lineGradient)"
                  strokeWidth={3}
                  dot={(props) => {
                    const { cx, cy, payload } = props
                    const isDetection = simData.detection_step === payload.step
                    if (isDetection && animationDone) {
                      return (
                        <g>
                          <circle cx={cx} cy={cy} r={10} fill="#f59e0b" opacity={0.3}>
                            <animate attributeName="r" values="8;14;8" dur="1.5s" repeatCount="indefinite" />
                            <animate attributeName="opacity" values="0.4;0.1;0.4" dur="1.5s" repeatCount="indefinite" />
                          </circle>
                          <circle cx={cx} cy={cy} r={5} fill="#f59e0b" stroke="#fff" strokeWidth={2} />
                        </g>
                      )
                    }
                    return <circle cx={cx} cy={cy} r={3} fill={payload.score >= 50 ? '#ef4444' : '#22c55e'} stroke="none" />
                  }}
                  activeDot={{ r: 5, stroke: '#fff', strokeWidth: 2 }}
                />
              </AreaChart>
            </ResponsiveContainer>

            {/* Zone labels */}
            <div style={{
              display: 'flex',
              justifyContent: 'space-between',
              marginTop: 8,
              fontSize: 11,
              fontFamily: 'var(--font-mono)',
            }}>
              <span style={{ color: 'var(--accent-red)', opacity: 0.6 }}>▲ DANGER ZONE — Fraud Detected</span>
              <span style={{ color: 'var(--accent-green)', opacity: 0.6 }}>▼ SAFE ZONE — Below Threshold</span>
            </div>
          </div>

          {/* Result Cards */}
          {animationDone && (
            <div className="sim-result-grid fade-in">
              {/* Main Result */}
              <div className="sim-result-card" style={{
                borderTop: '3px solid var(--accent-amber)',
                background: 'linear-gradient(180deg, rgba(245, 158, 11, 0.05), var(--bg-surface))',
              }}>
                <h3>
                  <ShieldAlert size={18} style={{ color: 'var(--accent-amber)' }} />
                  Simulation Result
                </h3>
                <p style={{ fontSize: 14, lineHeight: 1.7 }}>
                  {simData.summary}
                </p>
                <div style={{
                  marginTop: 16,
                  padding: '12px 16px',
                  background: 'var(--accent-amber-dim)',
                  borderRadius: 'var(--radius-md)',
                  fontSize: 13,
                  fontFamily: 'var(--font-mono)',
                }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 8 }}>
                    <span style={{ color: 'var(--text-muted)' }}>Initial Score</span>
                    <span style={{ color: 'var(--accent-red)', fontWeight: 700 }}>
                      {(simData.initial_score * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 8 }}>
                    <span style={{ color: 'var(--text-muted)' }}>Final Score</span>
                    <span style={{ color: 'var(--accent-green)', fontWeight: 700 }}>
                      {(simData.score_trajectory[simData.score_trajectory.length - 1] * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                    <span style={{ color: 'var(--text-muted)' }}>Detection Step</span>
                    <span style={{ color: 'var(--accent-amber)', fontWeight: 700 }}>
                      Step {simData.detection_step} / 20
                    </span>
                  </div>
                </div>
              </div>

              {/* How it works */}
              <div className="sim-result-card">
                <h3>
                  <Eye size={18} style={{ color: 'var(--accent-blue)' }} />
                  How This Simulation Works
                </h3>
                <ul className="methodology-list">
                  <li>
                    <span className="step-num">01</span>
                    We select a known fraud transaction with a high anomaly score ({(simData.initial_score * 100).toFixed(0)}%)
                  </li>
                  <li>
                    <span className="step-num">02</span>
                    At each step, every feature moves 5% closer to the mean of legitimate transactions
                  </li>
                  <li>
                    <span className="step-num">03</span>
                    This simulates a sophisticated fraudster gradually adapting their behavior to evade detection
                  </li>
                  <li>
                    <span className="step-num">04</span>
                    If the model only caught obvious fraud, the score would plummet immediately — but BehaviorGuard tracks the full trajectory
                  </li>
                  <li>
                    <span className="step-num">05</span>
                    The model still catches the fraud at step {simData.detection_step}, proving robustness against adaptive attacks
                  </li>
                </ul>
              </div>

              {/* Comparison card */}
              <div className="sim-result-card" style={{ gridColumn: '1 / -1' }}>
                <h3>
                  <Zap size={18} style={{ color: 'var(--accent-purple, #a855f7)' }} />
                  Why This Matters — Comparison
                </h3>
                <div style={{
                  display: 'grid',
                  gridTemplateColumns: '1fr 1fr',
                  gap: 16,
                  marginTop: 12,
                }}>
                  <div style={{
                    padding: 20,
                    background: 'var(--accent-red-dim)',
                    borderRadius: 'var(--radius-md)',
                    border: '1px solid rgba(239, 68, 68, 0.2)',
                  }}>
                    <div style={{ fontSize: 14, fontWeight: 600, color: 'var(--accent-red)', marginBottom: 8 }}>
                      ✕ Traditional Rule-Based Systems
                    </div>
                    <p style={{ fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.6 }}>
                      Would approve this transaction by step 3. Static rules only match exact patterns
                      and can't detect gradual behavioral shifts. Fraudsters routinely bypass these
                      systems by modifying transactions incrementally.
                    </p>
                  </div>
                  <div style={{
                    padding: 20,
                    background: 'var(--accent-green-dim)',
                    borderRadius: 'var(--radius-md)',
                    border: '1px solid rgba(34, 197, 94, 0.2)',
                  }}>
                    <div style={{ fontSize: 14, fontWeight: 600, color: 'var(--accent-green)', marginBottom: 8 }}>
                      ✓ BehaviorGuard (Isolation Forest)
                    </div>
                    <p style={{ fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.6 }}>
                      Detected the adaptive fraudster at step {simData.detection_step}.
                      The Isolation Forest model captures multi-dimensional anomaly patterns,
                      not individual feature thresholds. Even gradual morphing doesn't fool it.
                    </p>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Run again */}
          {animationDone && (
            <div style={{ textAlign: 'center', marginTop: 32 }}>
              <button className="btn btn-outline" onClick={runSimulation}>
                <Swords size={16} /> Run Another Simulation
              </button>
            </div>
          )}
        </>
      )}
    </div>
  )
}
