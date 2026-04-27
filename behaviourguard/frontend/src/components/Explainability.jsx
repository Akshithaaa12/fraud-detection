import { Brain, AlertTriangle, ShieldCheck, ArrowRight } from 'lucide-react'
import { useMemo } from 'react'

export default function Explainability({ result }) {
  const shapData = useMemo(() => {
    if (!result?.shap_explanation) return []
    return result.shap_explanation.map(s => ({
      ...s,
      absValue: Math.abs(s.shap_value),
      isSuspicious: s.shap_value < 0,
    }))
  }, [result])

  const maxAbsShap = useMemo(() => {
    if (!shapData.length) return 1
    return Math.max(...shapData.map(s => s.absValue), 0.01)
  }, [shapData])

  if (!result) {
    return (
      <div className="fade-in">
        <div className="explain-header">
          <h2>Why Was This Transaction Flagged?</h2>
          <p style={{ color: 'var(--text-muted)', marginTop: 8, fontStyle: 'italic' }}>
            BehaviorGuard doesn't just detect fraud — it explains every decision
          </p>
        </div>
        <div className="card">
          <div className="placeholder">
            <div className="placeholder-icon"><Brain size={28} /></div>
            <h3>No Transaction Analyzed</h3>
            <p>Analyze a transaction in Manual Predict to see the SHAP explanation here.</p>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="fade-in">
      {/* Header */}
      <div className="explain-header">
        <h2>Why Was This Transaction Flagged?</h2>
        <p>
          BehaviorGuard doesn't just detect fraud — it explains every decision
        </p>
        <div style={{ marginTop: 16 }}>
          <span className={`risk-badge risk-${result.risk_level}`} style={{ fontSize: 13, padding: '6px 14px' }}>
            {result.risk_level} RISK — {(result.anomaly_score * 100).toFixed(1)}% Anomaly Score
          </span>
        </div>
      </div>

      {/* SHAP Bar Chart */}
      <div className="card card-glow-blue" style={{ maxWidth: 800, margin: '0 auto 32px' }}>
        <div className="card-title" style={{ marginBottom: 24 }}>
          <Brain size={16} /> Feature Contribution Analysis (SHAP Values)
        </div>

        {/* Legend */}
        <div style={{ display: 'flex', justifyContent: 'center', gap: 30, marginBottom: 24, fontSize: 12 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <div style={{ width: 14, height: 14, borderRadius: 3, background: 'linear-gradient(90deg, #f59e0b, #e67e22)' }} />
            <span style={{ color: 'var(--text-secondary)' }}>Increases Suspicion →</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <div style={{ width: 14, height: 14, borderRadius: 3, background: 'linear-gradient(90deg, #14b8a6, #0d9488)' }} />
            <span style={{ color: 'var(--text-secondary)' }}>← Decreases Suspicion</span>
          </div>
        </div>

        {/* Bars */}
        <div className="shap-chart-container">
          {shapData.map((s, i) => {
            const barWidth = (s.absValue / maxAbsShap) * 45
            return (
              <div key={i} className="shap-bar-row" style={{ animationDelay: `${i * 0.1}s` }}>
                <div className="shap-feature-name">{s.feature}</div>
                <div className="shap-bar-track">
                  <div className="shap-bar-center" />
                  <div
                    className={`shap-bar ${s.isSuspicious ? 'positive' : 'negative'}`}
                    style={{
                      width: `${barWidth}%`,
                      animationDelay: `${i * 0.15}s`,
                      animation: `fadeIn 0.6s ease ${i * 0.15}s forwards`,
                      opacity: 0,
                    }}
                  >
                    {barWidth > 10 && (
                      <span style={{ fontSize: 10 }}>{s.shap_value.toFixed(3)}</span>
                    )}
                  </div>
                </div>
                <div className="shap-value-label" style={{ color: s.isSuspicious ? 'var(--accent-amber)' : 'var(--accent-teal)' }}>
                  {s.shap_value.toFixed(4)}
                </div>
              </div>
            )
          })}
        </div>
      </div>

      {/* Explanation Cards */}
      <div className="explanation-cards">
        <div style={{ textAlign: 'center', marginBottom: 16 }}>
          <h3 style={{ fontSize: 18, fontWeight: 600, color: 'var(--text-primary)' }}>
            Plain English Explanations
          </h3>
          <p style={{ fontSize: 13, color: 'var(--text-muted)', marginTop: 4 }}>
            Each feature's impact on the fraud decision, explained
          </p>
        </div>

        {shapData.map((s, i) => (
          <div
            key={i}
            className={`explanation-card ${s.isSuspicious ? 'suspicious' : 'safe'}`}
            style={{
              animation: `fadeIn 0.5s ease ${0.3 + i * 0.1}s forwards`,
              opacity: 0,
            }}
          >
            <div className="explanation-icon">
              {s.isSuspicious ? '🔶' : '🟢'}
            </div>
            <div className="explanation-text">
              <strong>{s.feature} = {s.feature_value.toFixed(2)}</strong>
              <br />
              {s.explanation}
              <br />
              <span style={{ fontSize: 11, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
                SHAP value: {s.shap_value.toFixed(4)} | Z-score: {s.z_score.toFixed(2)} | {s.direction}
              </span>
            </div>
          </div>
        ))}
      </div>

      {/* Bottom note */}
      <div style={{ textAlign: 'center', marginTop: 40, padding: '20px 0' }}>
        <div style={{
          display: 'inline-flex',
          alignItems: 'center',
          gap: 8,
          padding: '10px 20px',
          background: 'var(--accent-blue-dim)',
          borderRadius: 'var(--radius-md)',
          fontSize: 13,
          color: 'var(--accent-blue)',
          fontWeight: 500,
        }}>
          <Brain size={16} />
          Powered by SHAP (SHapley Additive exPlanations) — a game-theoretic approach to ML explainability
        </div>
      </div>
    </div>
  )
}
