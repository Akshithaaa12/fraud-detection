import { useMemo } from 'react'
import { BarChart3 } from 'lucide-react'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  PieChart, Pie, Cell, LineChart, Line, Area, AreaChart, Legend,
} from 'recharts'

const COLORS = {
  blue: '#3b82f6',
  red: '#ef4444',
  amber: '#f59e0b',
  green: '#22c55e',
  cyan: '#06b6d4',
  purple: '#a855f7',
}

function CustomTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  return (
    <div className="custom-tooltip">
      <div className="label">{label}</div>
      {payload.map((p, i) => (
        <div key={i} className="value" style={{ color: p.color }}>
          {p.name}: {typeof p.value === 'number' ? p.value.toFixed(2) : p.value}
        </div>
      ))}
    </div>
  )
}

export default function Analytics({ transactions }) {
  // Hourly volume
  const hourlyData = useMemo(() => {
    const hours = Array.from({ length: 24 }, (_, i) => ({
      hour: `${i.toString().padStart(2, '0')}:00`,
      total: 0,
      fraud: 0,
    }))
    transactions.forEach(tx => {
      const h = new Date(tx.timestamp).getHours()
      hours[h].total++
      if (tx.is_fraud) hours[h].fraud++
    })
    return hours
  }, [transactions])

  // Risk distribution histogram
  const riskDistribution = useMemo(() => {
    const bins = Array.from({ length: 20 }, (_, i) => ({
      range: `${(i * 5)}–${((i + 1) * 5)}%`,
      count: 0,
    }))
    transactions.forEach(tx => {
      const bi = Math.min(19, Math.floor(tx.risk_score * 20))
      bins[bi].count++
    })
    return bins
  }, [transactions])

  // Risk level breakdown
  const riskBreakdown = useMemo(() => {
    const counts = { NONE: 0, LOW: 0, MEDIUM: 0, HIGH: 0, CRITICAL: 0 }
    transactions.forEach(tx => { counts[tx.risk_level] = (counts[tx.risk_level] || 0) + 1 })
    return [
      { name: 'None', value: counts.NONE, color: COLORS.green },
      { name: 'Low', value: counts.LOW, color: COLORS.cyan },
      { name: 'Medium', value: counts.MEDIUM, color: COLORS.amber },
      { name: 'High', value: counts.HIGH, color: '#f97316' },
      { name: 'Critical', value: counts.CRITICAL, color: COLORS.red },
    ].filter(d => d.value > 0)
  }, [transactions])

  // Trend line (last 50)
  const trendData = useMemo(() => {
    return transactions.slice(0, 50).reverse().map((tx, i) => ({
      index: i + 1,
      score: parseFloat((tx.risk_score * 100).toFixed(1)),
      fraud: tx.is_fraud ? 100 : null,
    }))
  }, [transactions])

  if (transactions.length === 0) {
    return (
      <div className="placeholder fade-in">
        <div className="placeholder-icon"><BarChart3 size={28} style={{ color: 'var(--accent-blue)' }} /></div>
        <h3>No Data Yet</h3>
        <p>Process some transactions in the Live Monitor tab to see analytics here.</p>
      </div>
    )
  }

  return (
    <div className="fade-in">
      <div className="analytics-grid">
        {/* Hourly Volume */}
        <div className="chart-card">
          <div className="chart-title">Hourly Transaction Volume</div>
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={hourlyData}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
              <XAxis dataKey="hour" tick={{ fontSize: 10 }} interval={2} />
              <YAxis tick={{ fontSize: 10 }} />
              <Tooltip content={<CustomTooltip />} />
              <Bar dataKey="total" name="Total" fill={COLORS.blue} radius={[3, 3, 0, 0]} opacity={0.7} />
              <Bar dataKey="fraud" name="Fraud" fill={COLORS.red} radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Risk Distribution */}
        <div className="chart-card">
          <div className="chart-title">Risk Score Distribution</div>
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={riskDistribution}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
              <XAxis dataKey="range" tick={{ fontSize: 9 }} interval={3} />
              <YAxis tick={{ fontSize: 10 }} />
              <Tooltip content={<CustomTooltip />} />
              <Bar dataKey="count" name="Count" fill={COLORS.amber} radius={[3, 3, 0, 0]} opacity={0.8} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Risk Level Donut */}
        <div className="chart-card">
          <div className="chart-title">Risk Level Breakdown</div>
          <ResponsiveContainer width="100%" height={260}>
            <PieChart>
              <Pie
                data={riskBreakdown}
                cx="50%"
                cy="50%"
                innerRadius={60}
                outerRadius={95}
                paddingAngle={3}
                dataKey="value"
                stroke="none"
              >
                {riskBreakdown.map((entry, i) => (
                  <Cell key={i} fill={entry.color} />
                ))}
              </Pie>
              <Tooltip content={<CustomTooltip />} />
              <Legend
                iconType="circle"
                iconSize={8}
                formatter={(value) => <span style={{ color: 'var(--text-secondary)', fontSize: 12 }}>{value}</span>}
              />
            </PieChart>
          </ResponsiveContainer>
        </div>

        {/* Score Trend */}
        <div className="chart-card">
          <div className="chart-title">Risk Score Trend (Last 50)</div>
          <ResponsiveContainer width="100%" height={260}>
            <AreaChart data={trendData}>
              <defs>
                <linearGradient id="scoreFill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor={COLORS.blue} stopOpacity={0.3} />
                  <stop offset="100%" stopColor={COLORS.blue} stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
              <XAxis dataKey="index" tick={{ fontSize: 10 }} />
              <YAxis domain={[0, 100]} tick={{ fontSize: 10 }} />
              <Tooltip content={<CustomTooltip />} />
              <Area type="monotone" dataKey="score" name="Risk %" stroke={COLORS.blue} fill="url(#scoreFill)" strokeWidth={2} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  )
}

