import { useState, useCallback } from 'react'
import axios from 'axios'
import { Search, Shuffle, CheckCircle, XCircle, Clock, ArrowRight, AlertTriangle } from 'lucide-react'

const API = 'http://localhost:8000'

const FEATURE_NAMES = [
  'Time', ...Array.from({ length: 28 }, (_, i) => `V${i + 1}`), 'Amount'
]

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

export default function ManualPredict({ analyzeTransaction, addTransaction, setLastResult, apiOnline, setTab }) {
  const [amount, setAmount] = useState(150)
  const [time, setTime] = useState(50000)
  const [vFeatures, setVFeatures] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [fullFeatures, setFullFeatures] = useState({})

  const fillSample = useCallback(async (fraud) => {
    let features
    if (apiOnline) {
      try {
        const r = await axios.get(`${API}/random-sample?fraud=${fraud}`)
        features = r.data.features
      } catch {
        features = randomFeatures(fraud)
      }
    } else {
      features = randomFeatures(fraud)
    }

    setAmount(parseFloat((features.Amount || features.amount || features.TransactionAmt || 0).toFixed(2)))
    setTime(parseFloat((features.Time || features.time || features.TransactionDT || features.transaction_hour || 0).toFixed(0)))

    const vVals = Array.from({ length: 28 }, (_, i) =>
      (features[`V${i + 1}`] || 0).toFixed(4)
    ).join(', ')
    setVFeatures(vVals)
    setFullFeatures(features)
  }, [apiOnline])

  const runAnalysis = useCallback(async () => {
    setLoading(true)
    try {
      const vArr = vFeatures.split(',').map(v => parseFloat(v.trim()) || 0)
      const features = { ...fullFeatures, Amount: amount, Time: time }
      for (let i = 0; i < 28; i++) {
        features[`V${i + 1}`] = vArr[i] || 0
      }

      const res = await analyzeTransaction(features)
      setResult(res)
      setLastResult(res)
      addTransaction(features, res)
    } catch (err) {
      console.error(err)
    } finally {
      setLoading(false)
    }
  }, [amount, time, vFeatures, analyzeTransaction, addTransaction, setLastResult])

  return (
    <div className="predict-layout fade-in">
      {/* LEFT: Form */}
      <div className="predict-form">
        <div className="card">
          <div className="card-title"><Search size={16} /> Transaction Input</div>

          <div className="form-group">
            <label className="form-label">Amount (USD)</label>
            <div className="slider-container">
              <input
                type="range"
                min="0"
                max="5000"
                step="1"
                value={amount}
                onChange={e => setAmount(parseFloat(e.target.value))}
              />
              <span className="slider-value">${amount.toFixed(0)}</span>
            </div>
          </div>

          <div className="form-group">
            <label className="form-label">Time (seconds from epoch)</label>
            <div className="slider-container">
              <input
                type="range"
                min="0"
                max="172800"
                step="100"
                value={time}
                onChange={e => setTime(parseFloat(e.target.value))}
              />
              <span className="slider-value">{time}</span>
            </div>
          </div>

          <div className="form-group">
            <label className="form-label">V1–V28 Features (comma-separated)</label>
            <textarea
              className="form-input"
              rows={4}
              placeholder="Enter 28 comma-separated values for V1 through V28..."
              value={vFeatures}
              onChange={e => setVFeatures(e.target.value)}
            />
          </div>

          <div style={{ display: 'flex', gap: 10, marginBottom: 20 }}>
            <button className="btn btn-danger btn-sm" onClick={() => fillSample(true)}>
              <Shuffle size={14} /> Random Fraud Sample
            </button>
            <button className="btn btn-outline btn-sm" onClick={() => fillSample(false)}>
              <Shuffle size={14} /> Random Legitimate Sample
            </button>
          </div>

          <button
            className="btn btn-primary btn-full btn-lg"
            onClick={runAnalysis}
            disabled={loading}
          >
            {loading ? (
              <><div className="spinner" /> Analyzing...</>
            ) : (
              <><Search size={18} /> Run Analysis</>
            )}
          </button>
        </div>
      </div>

      {/* RIGHT: Result Panel */}
      <div className="result-panel">
        {result ? (
          <div className="card fade-in" style={{ padding: 0 }}>
            {/* Verdict */}
            <div className={`verdict ${result.prediction === 'FRAUD' || result.is_fraud ? 'fraud' : 'legit'}`}>
              <div className="verdict-label">
                {result.prediction === 'FRAUD' || result.is_fraud ? '⚠ FRAUD DETECTED' : '✓ LEGITIMATE'}
              </div>
              
              {/* Three Metric Cards */}
              <div style={{ display: 'flex', justifyContent: 'center', gap: 12, marginTop: 16 }}>
                {/* Isolation Forest */}
                <div style={{ background: 'rgba(0,0,0,0.2)', padding: 12, borderRadius: 8, minWidth: 100 }}>
                  <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 4 }}>Anomaly Score</div>
                  <div style={{ fontSize: 18, fontWeight: 700, color: 'var(--accent-blue)' }}>
                    {((result.if_score !== undefined ? result.if_score : result.anomaly_score) * 100).toFixed(1)}%
                  </div>
                </div>

                {/* XGBoost */}
                <div style={{ background: 'rgba(0,0,0,0.2)', padding: 12, borderRadius: 8, minWidth: 100 }}>
                  <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 4 }}>Fraud Probability</div>
                  <div style={{ fontSize: 18, fontWeight: 700, color: 'var(--accent-amber)' }}>
                    {((result.xgb_probability !== undefined ? result.xgb_probability : result.anomaly_score) * 100).toFixed(1)}%
                  </div>
                </div>

                {/* Hybrid / Final */}
                <div style={{ background: 'rgba(0,0,0,0.2)', padding: 12, borderRadius: 8, minWidth: 100 }}>
                  <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 4 }}>Final Risk Score</div>
                  <div style={{ fontSize: 18, fontWeight: 700, color: result.prediction === 'FRAUD' || result.is_fraud ? 'var(--accent-red)' : 'var(--accent-green)' }}>
                    {((result.hybrid_score !== undefined ? result.hybrid_score : result.anomaly_score) * 100).toFixed(1)}%
                  </div>
                </div>
              </div>

              <div style={{ marginTop: 16, fontSize: 13, color: 'var(--text-muted)' }}>
                Final decision is based on combined model outputs
              </div>

              <div style={{ marginTop: 12, fontSize: 12, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
                <Clock size={12} style={{ verticalAlign: 'middle', marginRight: 4 }} />
                {result.processing_time_ms}ms processing time
              </div>
            </div>

            <div style={{ padding: '0 24px 24px' }}>
              {/* Rules */}
              <div className="result-section">
                <h4>Rules Triggered</h4>
                <ul className="result-list">
                  {result.rules_triggered.map((r, i) => (
                    <li key={i}>{r}</li>
                  ))}
                </ul>
              </div>

              {/* Recommendations */}
              <div className="result-section">
                <h4>Recommendations</h4>
                <ul className="result-list">
                  {result.recommendations.map((r, i) => (
                    <li key={i}>{r}</li>
                  ))}
                </ul>
              </div>

              {/* Link to Explainability */}
              {result.is_fraud && (
                <button
                  className="btn btn-amber btn-full"
                  onClick={() => setTab('explain')}
                  style={{ marginTop: 8 }}
                >
                  See Why This Was Flagged <ArrowRight size={16} />
                </button>
              )}
            </div>
          </div>
        ) : (
          <div className="card">
            <div className="placeholder">
              <div className="placeholder-icon"><Search size={28} /></div>
              <h3>Awaiting Analysis</h3>
              <p>Fill in transaction details on the left, or click "Random Fraud Sample" to auto-fill, then run the analysis.</p>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
