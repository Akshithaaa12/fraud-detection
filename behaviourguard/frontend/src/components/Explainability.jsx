import { Brain, AlertTriangle, ShieldCheck, ArrowRight } from 'lucide-react'
import { useMemo } from 'react'

export default function Explainability({ result }) {
  const explanationData = useMemo(() => {
    if (!result?.explanation) return []
    // The impact represents the contribution. Positive values push the prediction towards FRAUD.
    return result.explanation.map(s => ({
      ...s,
      absValue: Math.abs(s.impact),
      isSuspicious: s.impact > 0, // > 0 means it increases fraud probability (Red)
    }))
  }, [result])

  const maxAbsImpact = useMemo(() => {
    if (!explanationData.length) return 1
    return Math.max(...explanationData.map(s => s.absValue), 0.01)
  }, [explanationData])

  if (!result) {
    return (
      <div className="fade-in">
        <div className="explain-header">
          <h2>Why flagged?</h2>
          <p style={{ color: 'var(--text-muted)', marginTop: 8, fontStyle: 'italic' }}>
            Explanation shows key factors contributing to fraud detection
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

  // If normal or no explanation
  if (result.prediction !== 'FRAUD' || !explanationData.length) {
    return (
      <div className="fade-in">
        <div className="explain-header">
          <h2>Transaction is Normal</h2>
          <p>
            Explanation shows key factors contributing to fraud detection. This transaction was not flagged as fraud.
          </p>
        </div>
        <div className="card card-glow-teal" style={{ maxWidth: 800, margin: '0 auto 32px', textAlign: 'center', padding: '40px 20px' }}>
          <ShieldCheck size={48} color="var(--accent-teal)" style={{ margin: '0 auto 16px' }} />
          <h3>No Fraud Detected</h3>
          <p style={{ color: 'var(--text-muted)', marginTop: 8 }}>
            The hybrid model found no suspicious patterns in this transaction. 
          </p>
        </div>
      </div>
    )
  }

  return (
    <div className="fade-in">
      {/* Header */}
      <div className="explain-header">
        <h2>Why flagged?</h2>
        <p>
          Explanation shows key factors contributing to fraud detection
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
            <div style={{ width: 14, height: 14, borderRadius: 3, background: 'linear-gradient(90deg, #ef4444, #dc2626)' }} />
            <span style={{ color: 'var(--text-secondary)' }}>Increases Suspicion (+ Impact)</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <div style={{ width: 14, height: 14, borderRadius: 3, background: 'linear-gradient(90deg, #22c55e, #16a34a)' }} />
            <span style={{ color: 'var(--text-secondary)' }}>Decreases Suspicion (- Impact)</span>
          </div>
        </div>

        {/* Bars */}
        <div className="shap-chart-container">
          {explanationData.map((s, i) => {
            const barWidth = (s.absValue / maxAbsImpact) * 45
            // Use custom styling classes for red/green
            return (
              <div key={i} className="shap-bar-row" style={{ animationDelay: `${i * 0.1}s` }}>
                <div className="shap-feature-name">{s.feature}</div>
                <div className="shap-bar-track">
                  <div className="shap-bar-center" />
                  <div
                    className="shap-bar"
                    style={{
                      width: `${barWidth}%`,
                      background: s.isSuspicious ? 'linear-gradient(90deg, #ef4444, #dc2626)' : 'linear-gradient(90deg, #22c55e, #16a34a)',
                      left: s.isSuspicious ? '50%' : `calc(50% - ${barWidth}%)`,
                      transformOrigin: s.isSuspicious ? 'left' : 'right',
                      animationDelay: `${i * 0.15}s`,
                      animation: `fadeIn 0.6s ease ${i * 0.15}s forwards`,
                      opacity: 0,
                    }}
                  >
                    {barWidth > 10 && (
                      <span style={{ fontSize: 10, color: 'white', padding: '0 4px', position: 'absolute', [s.isSuspicious ? 'left' : 'right']: '4px' }}>
                        {s.impact > 0 ? '+' : ''}{s.impact.toFixed(2)}
                      </span>
                    )}
                  </div>
                </div>
                <div className="shap-value-label" style={{ color: s.isSuspicious ? '#ef4444' : '#22c55e', fontWeight: 'bold' }}>
                  {s.impact > 0 ? '+' : ''}{s.impact.toFixed(4)}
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
            Top Features Impact
          </h3>
          <p style={{ fontSize: 13, color: 'var(--text-muted)', marginTop: 4 }}>
            Detailed breakdown of what triggered the fraud alert
          </p>
        </div>

        {explanationData.map((s, i) => (
          <div
            key={i}
            className={`explanation-card`}
            style={{
              animation: `fadeIn 0.5s ease ${0.3 + i * 0.1}s forwards`,
              opacity: 0,
              borderLeft: `4px solid ${s.isSuspicious ? '#ef4444' : '#22c55e'}`
            }}
          >
            <div className="explanation-icon" style={{ fontSize: 20 }}>
              {s.isSuspicious ? '🚨' : '✅'}
            </div>
            <div className="explanation-text">
              <strong style={{ display: 'block', fontSize: 15, marginBottom: 4 }}>
                {s.feature}
              </strong>
              <span style={{ color: 'var(--text-secondary)' }}>
                This feature {s.isSuspicious ? 'increased' : 'decreased'} the fraud probability by {s.absValue.toFixed(4)}.
              </span>
              <br />
              <span style={{ fontSize: 11, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', display: 'inline-block', marginTop: 6, background: 'var(--surface)', padding: '2px 6px', borderRadius: 4 }}>
                SHAP Impact: {s.impact > 0 ? '+' : ''}{s.impact.toFixed(4)}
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
          Powered by SHAP (SHapley Additive exPlanations)
        </div>
      </div>
    </div>
  )
}
