import React, { useState, useEffect } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  FileText,
  Activity,
  ArrowRight,
  TrendingUp,
  Filter,
  RefreshCw,
  Eye,
  ShieldAlert,
  Stethoscope,
  Sparkles
} from 'lucide-react';
import { api } from '../services/api';
import { StatusBadge } from '../components/StatusBadge';

export function ClinicianDashboard({ onSelectCase, onNewUpload, onNavigateCompare }) {
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [filterRisk, setFilterRisk] = useState('ALL');

  const fetchStats = () => {
    setLoading(true);
    setError('');
    api.getStatsSummary()
      .then(data => {
        setStats(data);
        setLoading(false);
      })
      .catch(err => {
        setError(err.message || 'Failed to load clinician dashboard metrics.');
        setLoading(false);
      });
  };

  useEffect(() => {
    fetchStats();
  }, []);

  const filteredCases = (stats?.recent_cases || []).filter(c => {
    if (filterRisk === 'ALL') return true;
    if (filterRisk === 'HIGH_RISK') return c.malignancy_risk === 'CRITICAL' || c.malignancy_risk === 'HIGH';
    return c.malignancy_risk === filterRisk;
  });

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      {/* Clinician Welcome Banner */}
      <div className="bg-gradient-to-r from-slate-900 via-brand-950 to-slate-900 rounded-2xl p-6 text-white shadow-md relative overflow-hidden">
        <div className="relative z-10 flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
          <div className="space-y-1">
            <div className="flex items-center space-x-2">
              <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-brand-500/30 text-brand-300 border border-brand-400/30 uppercase tracking-wider">
                Clinical Decision Support
              </span>
              <span className="text-xs text-slate-400 font-mono">DermAI Triage Engine</span>
            </div>
            <h1 className="text-2xl font-bold tracking-tight">Clinician Diagnostic Triage Dashboard</h1>
            <p className="text-xs text-slate-300 max-w-2xl">
              Real-time monitoring of dermatological cases, AI diagnostic inferences, calibrated risk tiers, and pathological review pipelines.
            </p>
          </div>

          <div className="flex items-center space-x-3">
            <button
              onClick={fetchStats}
              disabled={loading}
              className="inline-flex items-center space-x-1.5 px-3 py-2 rounded-xl text-xs font-semibold bg-white/10 hover:bg-white/20 text-white transition-colors border border-white/10"
              title="Refresh Dashboard"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
              <span>Sync</span>
            </button>
            <button
              onClick={onNewUpload}
              className="inline-flex items-center space-x-2 px-4 py-2 rounded-xl text-xs font-semibold bg-brand-500 hover:bg-brand-600 text-white shadow-md shadow-brand-500/30 transition-all hover:scale-[1.02]"
            >
              <Activity className="w-4 h-4" />
              <span>Ingest Lesion</span>
            </button>
          </div>
        </div>
      </div>

      {/* KPI Statistic Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3.5">
        <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm space-y-1">
          <span className="text-[11px] font-medium text-slate-500 flex items-center justify-between">
            <span>Total Encounters</span>
            <FileText className="w-4 h-4 text-slate-400" />
          </span>
          <div className="text-2xl font-bold font-mono text-slate-900">{stats?.total_cases ?? '—'}</div>
          <p className="text-[10px] text-slate-400">Database Records</p>
        </div>

        <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm space-y-1">
          <span className="text-[11px] font-medium text-slate-500 flex items-center justify-between">
            <span>Pending Analysis</span>
            <Clock className="w-4 h-4 text-amber-500" />
          </span>
          <div className="text-2xl font-bold font-mono text-amber-600">{stats?.draft_cases ?? '—'}</div>
          <p className="text-[10px] text-slate-400">Awaiting Neural Inference</p>
        </div>

        <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm space-y-1">
          <span className="text-[11px] font-medium text-slate-500 flex items-center justify-between">
            <span>AI Analyzed</span>
            <Sparkles className="w-4 h-4 text-brand-600" />
          </span>
          <div className="text-2xl font-bold font-mono text-brand-700">{stats?.analyzed_cases ?? '—'}</div>
          <p className="text-[10px] text-slate-400">Inference Complete</p>
        </div>

        <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm space-y-1">
          <span className="text-[11px] font-medium text-slate-500 flex items-center justify-between">
            <span>Pathologist Signed</span>
            <CheckCircle2 className="w-4 h-4 text-emerald-600" />
          </span>
          <div className="text-2xl font-bold font-mono text-emerald-700">{stats?.reviewed_cases ?? '—'}</div>
          <p className="text-[10px] text-slate-400">Clinically Validated</p>
        </div>

        <div className="bg-white p-4 rounded-xl border border-rose-200 bg-rose-50/30 shadow-sm space-y-1 col-span-2 lg:col-span-1">
          <span className="text-[11px] font-medium text-rose-700 flex items-center justify-between">
            <span>High/Critical Risk</span>
            <AlertTriangle className="w-4 h-4 text-rose-600" />
          </span>
          <div className="text-2xl font-bold font-mono text-rose-700">
            {(stats?.critical_risk_cases ?? 0) + (stats?.high_risk_cases ?? 0)}
          </div>
          <p className="text-[10px] text-rose-600">Melanoma, BCC & SCC Priority</p>
        </div>
      </div>

      {/* Main Triage Worklist */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="p-5 border-b border-slate-100 flex flex-col sm:flex-row justify-between items-start sm:items-center gap-3">
          <div>
            <h2 className="text-base font-bold text-slate-900 flex items-center space-x-2">
              <Stethoscope className="w-5 h-5 text-brand-600" />
              <span>Prioritized Clinical Triage Queue</span>
            </h2>
            <p className="text-xs text-slate-500">
              Diagnostic encounters sorted by clinical encounter recency and AI malignancy risk tier.
            </p>
          </div>

          {/* Risk Level Filter Pills */}
          <div className="flex items-center space-x-1.5 bg-slate-50 p-1 rounded-xl border border-slate-200 text-xs">
            <span className="px-2 text-slate-400 text-[11px] font-medium flex items-center space-x-1">
              <Filter className="w-3 h-3" />
              <span>Risk:</span>
            </span>
            {['ALL', 'HIGH_RISK', 'MODERATE', 'LOW'].map(tier => (
              <button
                key={tier}
                onClick={() => setFilterRisk(tier)}
                className={`px-2.5 py-1 rounded-lg text-xs font-semibold transition-all ${
                  filterRisk === tier
                    ? 'bg-white text-slate-900 shadow-sm border border-slate-200'
                    : 'text-slate-500 hover:text-slate-800'
                }`}
              >
                {tier === 'HIGH_RISK' ? 'Critical & High' : tier}
              </button>
            ))}
          </div>
        </div>

        {/* Worklist Table */}
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-500 font-semibold uppercase text-[10px] tracking-wider">
                <th className="py-3 px-4">Case Identifier</th>
                <th className="py-3 px-4">Patient Pseudo-ID</th>
                <th className="py-3 px-4">Lifecycle Status</th>
                <th className="py-3 px-4">AI Top Prediction</th>
                <th className="py-3 px-4">Confidence</th>
                <th className="py-3 px-4">Malignancy Risk</th>
                <th className="py-3 px-4 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-slate-700">
              {loading ? (
                <tr>
                  <td colSpan="7" className="py-12 text-center text-slate-400">
                    <RefreshCw className="w-6 h-6 animate-spin mx-auto mb-2 text-brand-600" />
                    <span>Loading prioritized queue...</span>
                  </td>
                </tr>
              ) : filteredCases.length === 0 ? (
                <tr>
                  <td colSpan="7" className="py-12 text-center text-slate-400 italic">
                    No cases match the selected triage criteria.
                  </td>
                </tr>
              ) : (
                filteredCases.map(c => {
                  const isCrit = c.malignancy_risk === 'CRITICAL';
                  const isHigh = c.malignancy_risk === 'HIGH';
                  const isMod = c.malignancy_risk === 'MODERATE';

                  return (
                    <tr
                      key={c.case_id}
                      className="hover:bg-slate-50/70 transition-colors cursor-pointer group"
                      onClick={() => onSelectCase(c.case_id)}
                    >
                      <td className="py-3 px-4 font-mono font-bold text-slate-900 flex items-center space-x-2">
                        <span>{c.case_number}</span>
                      </td>
                      <td className="py-3 px-4 font-mono text-slate-600">{c.patient_pseudo_id}</td>
                      <td className="py-3 px-4">
                        <StatusBadge status={c.current_status} />
                      </td>
                      <td className="py-3 px-4">
                        {c.predicted_class ? (
                          <span className="font-bold text-slate-800 bg-slate-100 px-2 py-0.5 rounded border border-slate-200">
                            {c.predicted_class}
                          </span>
                        ) : (
                          <span className="text-slate-400 italic">Not evaluated</span>
                        )}
                      </td>
                      <td className="py-3 px-4 font-mono">
                        {c.confidence != null ? `${(c.confidence * 100).toFixed(1)}%` : '—'}
                      </td>
                      <td className="py-3 px-4">
                        {c.malignancy_risk ? (
                          <span
                            className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase tracking-wider inline-flex items-center space-x-1 ${
                              isCrit
                                ? 'bg-rose-100 text-rose-800 border border-rose-300'
                                : isHigh
                                ? 'bg-orange-100 text-orange-800 border border-orange-300'
                                : isMod
                                ? 'bg-amber-100 text-amber-800 border border-amber-300'
                                : 'bg-emerald-100 text-emerald-800 border border-emerald-300'
                            }`}
                          >
                            {(isCrit || isHigh) && <AlertTriangle className="w-3 h-3 mr-0.5" />}
                            <span>{c.malignancy_risk}</span>
                          </span>
                        ) : (
                          <span className="text-slate-400">—</span>
                        )}
                      </td>
                      <td className="py-3 px-4 text-right">
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectCase(c.case_id);
                          }}
                          className="inline-flex items-center space-x-1 text-brand-600 hover:text-brand-800 font-semibold text-xs group-hover:translate-x-0.5 transition-all"
                        >
                          <span>Review</span>
                          <ArrowRight className="w-3.5 h-3.5" />
                        </button>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

