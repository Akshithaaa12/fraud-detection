import { useState, useEffect, useCallback, useRef } from 'react'
import axios from 'axios'
import { Shield, Activity, BarChart3, Search, Brain, Swords, AlertTriangle, Wifi, WifiOff, FlaskConical } from 'lucide-react'
import './index.css'

import LiveMonitor from './components/LiveMonitor'
import Analytics from './components/Analytics'
import ManualPredict from './components/ManualPredict'
import Explainability from './components/Explainability'
import AdversarialSim from './components/AdversarialSim'
import PipelineInsights from './components/PipelineInsights'

const API = 'http://localhost:8000'

const TABS = [
  { key: 'monitor',   label: 'Live Monitor',     icon: Activity },
  { key: 'analytics', label: 'Analytics',         icon: BarChart3 },
  { key: 'predict',   label: 'Manual Predict',    icon: Search },
  { key: 'explain',   label: 'Why Flagged?',      icon: Brain,         badge: 'UNIQUE' },
  { key: 'adversarial', label: 'Adversarial Sim', icon: Swords,        badge: 'UNIQUE' },
  { key: 'pipeline',  label: 'Pipeline Insights', icon: FlaskConical,  badge: 'PHASE 2' },
]

/* ---------- demo data generators ---------- */
function randomFeatures(fraud = false) {
  const f = {}
  for (let i = 1; i <= 28; i++) {
    const base = fraud ? (Math.random() - 0.5) * 8 : (Math.random() - 0.5) * 2
    f[`V${i}`] = parseFloat(base.toFixed(4))
  }
  f.Amount = fraud
    ? parseFloat((Math.random() * 2000 + 500).toFixed(2))
    : parseFloat((Math.random() * 300 + 5).toFixed(2))
  f.Time = parseFloat((Math.random() * 172800).toFixed(0))
  return f
}

function generateDemoResult(features) {
  const extremes = Object.entries(features)
    .filter(([k]) => k.startsWith('V'))
    .map(([, v]) => Math.abs(v))
  const avgExtreme = extremes.reduce((a, b) => a + b, 0) / extremes.length
  const amountFactor = features.Amount > 500 ? 0.15 : 0
  let score = Math.min(0.99, Math.max(0.01, (avgExtreme / 5) + amountFactor + (Math.random() * 0.1 - 0.05)))
  score = parseFloat(score.toFixed(4))
  
  const if_score = Math.max(0.01, score - 0.1 + Math.random() * 0.2)
  const xgb_score = Math.max(0.01, score + 0.1 - Math.random() * 0.2)
  const hybrid_score = 0.5 * if_score + 0.5 * xgb_score
  
  const isFraud = hybrid_score >= 0.5
  const risk = hybrid_score >= 0.85 ? 'CRITICAL' : hybrid_score >= 0.7 ? 'HIGH' : hybrid_score >= 0.5 ? 'MEDIUM' : hybrid_score >= 0.3 ? 'LOW' : 'NONE'

  const shapFeatures = ['V14', 'V4', 'V12', 'V10', 'V17']
  const shapExplanation = shapFeatures.map((f, i) => {
    const sv = parseFloat(((Math.random() - 0.5) * 0.5 * (isFraud ? -1 : 1) * (5 - i) / 5).toFixed(4))
    const fv = features[f] || 0
    const z = parseFloat((fv / (1 + Math.random())).toFixed(1))
    return {
      feature: f,
      shap_value: sv,
      feature_value: fv,
      direction: sv < 0 ? 'increases suspicion' : 'decreases suspicion',
      z_score: z,
      explanation: `${f} = ${fv.toFixed(2)} — This is ${Math.abs(z).toFixed(1)} standard deviations ${z > 0 ? 'above' : 'below'} the normal mean, ${Math.abs(sv) > 0.15 ? 'strongly' : 'moderately'} associated with ${sv < 0 ? 'fraudulent' : 'legitimate'} transactions`,
    }
  })

  return {
    if_score: parseFloat(if_score.toFixed(4)),
    xgb_probability: parseFloat(xgb_score.toFixed(4)),
    hybrid_score: parseFloat(hybrid_score.toFixed(4)),
    prediction: isFraud ? 'FRAUD' : 'NORMAL',
    
    anomaly_score: score,
    is_fraud: isFraud,
    risk_level: risk,
    shap_explanation: shapExplanation,
    rules_triggered: isFraud
      ? ['Multiple features deviate significantly from normal', 'Unusual transaction amount pattern', 'Anomaly score exceeds threshold']
      : ['All features within normal range'],
    recommendations: isFraud
      ? ['Block transaction immediately', 'Flag account for review', 'Notify fraud team']
      : ['Approve transaction', 'Standard monitoring applies'],
    processing_time_ms: parseFloat((Math.random() * 50 + 10).toFixed(2)),
  }
}

export default function App() {
  const [tab, setTab] = useState('monitor')
  const [apiOnline, setApiOnline] = useState(false)
  const [lastResult, setLastResult] = useState(null)
  const [transactions, setTransactions] = useState([])

  // Health check
  useEffect(() => {
    const check = async () => {
      try {
        const r = await axios.get(`${API}/health`, { timeout: 2000 })
        setApiOnline(r.data?.model_ready || false)
      } catch {
        setApiOnline(false)
      }
    }
    check()
    const iv = setInterval(check, 10000)
    return () => clearInterval(iv)
  }, [])

  const analyzeTransaction = useCallback(async (features) => {
    if (apiOnline) {
      try {
        const r = await axios.post(`${API}/predict`, { features })
        return r.data
      } catch {
        return generateDemoResult(features)
      }
    }
    return generateDemoResult(features)
  }, [apiOnline])

  const addTransaction = useCallback((features, result) => {
    const tx = {
      id: `TX-${Date.now().toString(36).toUpperCase()}`,
      timestamp: new Date().toISOString(),
      amount: features.Amount || 0,
      risk_score: result.anomaly_score,
      risk_level: result.risk_level,
      is_fraud: result.is_fraud,
      status: result.is_fraud ? 'BLOCKED' : 'APPROVED',
      features,
      result,
    }
    setTransactions(prev => [tx, ...prev].slice(0, 200))
    return tx
  }, [])

  return (
    <div className="app">
      {/* Header */}
      <header className="app-header">
        <div className="app-logo">
          <div className="logo-icon">
            <Shield size={22} />
          </div>
          <div className="logo-text">
            <h1>BehaviorGuard</h1>
            <span>Explainable Fraud Detection</span>
          </div>
        </div>
        <div className="header-status">
          <div className="status-indicator">
            <div className={`status-dot ${apiOnline ? '' : 'offline'}`} />
            {apiOnline ? 'API Online' : 'Demo Mode'}
          </div>
        </div>
      </header>

      {/* Offline Banner */}
      {!apiOnline && (
        <div className="offline-banner">
          <AlertTriangle size={14} />
          API OFFLINE — Showing simulated demo data. Start the backend for live ML analysis.
        </div>
      )}

      {/* Tabs */}
      <div className="tab-strip">
        {TABS.map(t => (
          <button
            key={t.key}
            className={`tab-btn ${tab === t.key ? 'active' : ''}`}
            onClick={() => setTab(t.key)}
          >
            <t.icon size={16} />
            {t.label}
            {t.badge && <span className="tab-badge unique">{t.badge}</span>}
          </button>
        ))}
      </div>

      {/* Content */}
      <div className="tab-content">
        {tab === 'monitor' && (
          <LiveMonitor
            transactions={transactions}
            analyzeTransaction={analyzeTransaction}
            addTransaction={addTransaction}
            apiOnline={apiOnline}
          />
        )}
        {tab === 'analytics' && (
          <Analytics transactions={transactions} />
        )}
        {tab === 'predict' && (
          <ManualPredict
            analyzeTransaction={analyzeTransaction}
            addTransaction={addTransaction}
            setLastResult={setLastResult}
            apiOnline={apiOnline}
            setTab={setTab}
          />
        )}
        {tab === 'explain' && (
          <Explainability result={lastResult} />
        )}
        {tab === 'adversarial' && (
          <AdversarialSim apiOnline={apiOnline} />
        )}
        {tab === 'pipeline' && (
          <PipelineInsights />
        )}
      </div>
    </div>
  )
}
