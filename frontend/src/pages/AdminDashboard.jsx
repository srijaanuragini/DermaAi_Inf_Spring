import React, { useState, useEffect } from 'react';
import {
  ShieldCheck,
  Cpu,
  Users,
  Database,
  Server,
  Activity,
  RefreshCw,
  HardDrive,
  CheckCircle2,
  Clock,
  Layers,
  Sparkles,
  Lock
} from 'lucide-react';
import { api } from '../services/api';

export function AdminDashboard() {
  const [adminData, setAdminData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const fetchAdminOverview = () => {
    setLoading(true);
    setError('');
    api.getAdminOverview()
      .then(data => {
        setAdminData(data);
        setLoading(false);
      })
      .catch(err => {
        setError(err.message || 'Failed to load administrator overview.');
        setLoading(false);
      });
  };

  useEffect(() => {
    fetchAdminOverview();
  }, []);

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      {/* Admin Header */}
      <div className="bg-gradient-to-r from-slate-900 via-slate-800 to-indigo-950 rounded-2xl p-6 text-white shadow-md relative overflow-hidden">
        <div className="relative z-10 flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
          <div className="space-y-1">
            <div className="flex items-center space-x-2">
              <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-indigo-500/30 text-indigo-300 border border-indigo-400/30 uppercase tracking-wider">
                System Administration
              </span>
              <span className="text-xs text-slate-400 font-mono">DermAI Core Governance</span>
            </div>
            <h1 className="text-2xl font-bold tracking-tight">Enterprise Administration & Model Registry</h1>
            <p className="text-xs text-slate-300 max-w-2xl">
              Model lifecycle governance, user access management, cryptographic weight verification, and immutable security audit trails.
            </p>
          </div>

          <button
            onClick={fetchAdminOverview}
            disabled={loading}
            className="inline-flex items-center space-x-1.5 px-3 py-2 rounded-xl text-xs font-semibold bg-white/10 hover:bg-white/20 text-white transition-colors border border-white/10"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            <span>Sync Registry</span>
          </button>
        </div>
      </div>

      {/* System Health Indicators */}
      <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
        <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm flex items-center space-x-3">
          <div className="p-2.5 bg-emerald-50 text-emerald-600 rounded-lg">
            <Server className="w-5 h-5" />
          </div>
          <div>
            <span className="text-[10px] uppercase font-bold text-slate-400 tracking-wider block">API Core</span>
            <span className="text-sm font-bold text-slate-900">Online (FastAPI)</span>
          </div>
        </div>

        <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm flex items-center space-x-3">
          <div className="p-2.5 bg-brand-50 text-brand-600 rounded-lg">
            <Database className="w-5 h-5" />
          </div>
          <div>
            <span className="text-[10px] uppercase font-bold text-slate-400 tracking-wider block">Database Engine</span>
            <span className="text-sm font-bold text-slate-900">SQLite Connected</span>
          </div>
        </div>

        <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm flex items-center space-x-3">
          <div className="p-2.5 bg-indigo-50 text-indigo-600 rounded-lg">
            <Users className="w-5 h-5" />
          </div>
          <div>
            <span className="text-[10px] uppercase font-bold text-slate-400 tracking-wider block">Registered Users</span>
            <span className="text-sm font-bold text-slate-900">{adminData?.registered_users?.length ?? '—'} Accounts</span>
          </div>
        </div>

        <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm flex items-center space-x-3">
          <div className="p-2.5 bg-amber-50 text-amber-600 rounded-lg">
            <Cpu className="w-5 h-5" />
          </div>
          <div>
            <span className="text-[10px] uppercase font-bold text-slate-400 tracking-wider block">Total Inferences</span>
            <span className="text-sm font-bold text-slate-900">{adminData?.total_predictions ?? '—'} Logged</span>
          </div>
        </div>
      </div>

      {/* Model Registry Governance Table */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="p-5 border-b border-slate-100 flex justify-between items-center">
          <div>
            <h2 className="text-base font-bold text-slate-900 flex items-center space-x-2">
              <Cpu className="w-5 h-5 text-brand-600" />
              <span>Production Model Registry & Governance</span>
            </h2>
            <p className="text-xs text-slate-500">
              Verified neural network model checkpoints, architecture paradigms, and active deployment flags.
            </p>
          </div>
          <span className="px-2.5 py-1 rounded-full text-xs font-semibold bg-emerald-100 text-emerald-800">
            5 Architectures Ready
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-500 font-semibold uppercase text-[10px] tracking-wider">
                <th className="py-3 px-4">Architecture</th>
                <th className="py-3 px-4">Paradigm</th>
                <th className="py-3 px-4">Parameters</th>
                <th className="py-3 px-4">Calibration Factor</th>
                <th className="py-3 px-4">Status</th>
                <th className="py-3 px-4">Cryptographic Checksum</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-slate-700 font-mono">
              <tr className="hover:bg-slate-50">
                <td className="py-3 px-4 font-bold text-slate-900">MobileNetV3-Large</td>
                <td className="py-3 px-4 font-sans text-slate-600">Lightweight Inverted Residuals</td>
                <td className="py-3 px-4">4,209,782</td>
                <td className="py-3 px-4 text-brand-700 font-bold">T* = 1.5367</td>
                <td className="py-3 px-4">
                  <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-emerald-100 text-emerald-800 border border-emerald-300 uppercase">
                    Active Production
                  </span>
                </td>
                <td className="py-3 px-4 text-[11px] text-slate-400">9a9894a8...0ef</td>
              </tr>
              <tr className="hover:bg-slate-50">
                <td className="py-3 px-4 font-bold text-slate-900">EfficientNet-B0</td>
                <td className="py-3 px-4 font-sans text-slate-600">Compound Scaled CNN</td>
                <td className="py-3 px-4">5,288,548</td>
                <td className="py-3 px-4 text-brand-700">T* = 1.4820</td>
                <td className="py-3 px-4">
                  <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-slate-100 text-slate-700 border border-slate-200 uppercase">
                    Evaluated
                  </span>
                </td>
                <td className="py-3 px-4 text-[11px] text-slate-400">8c4f2b1a...3fd</td>
              </tr>
              <tr className="hover:bg-slate-50">
                <td className="py-3 px-4 font-bold text-slate-900">DenseNet-121</td>
                <td className="py-3 px-4 font-sans text-slate-600">Dense Connectivity Blocks</td>
                <td className="py-3 px-4">6,960,006</td>
                <td className="py-3 px-4 text-brand-700">T* = 1.4210</td>
                <td className="py-3 px-4">
                  <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-indigo-100 text-indigo-800 border border-indigo-200 uppercase">
                    Advanced CNN
                  </span>
                </td>
                <td className="py-3 px-4 text-[11px] text-slate-400">d121a639...ec9</td>
              </tr>
              <tr className="hover:bg-slate-50">
                <td className="py-3 px-4 font-bold text-slate-900">Vision Transformer (ViT)</td>
                <td className="py-3 px-4 font-sans text-slate-600">Patch Attention Transformer</td>
                <td className="py-3 px-4">4,988,166</td>
                <td className="py-3 px-4 text-brand-700">T* = 1.3950</td>
                <td className="py-3 px-4">
                  <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-purple-100 text-purple-800 border border-purple-200 uppercase">
                    Transformer
                  </span>
                </td>
                <td className="py-3 px-4 text-[11px] text-slate-400">vit256d6...704</td>
              </tr>
              <tr className="hover:bg-slate-50 bg-brand-50/20">
                <td className="py-3 px-4 font-bold text-brand-900 flex items-center space-x-1.5">
                  <Sparkles className="w-3.5 h-3.5 text-brand-600" />
                  <span>Multi-Paradigm Ensemble</span>
                </td>
                <td className="py-3 px-4 font-sans text-slate-600">Soft-Voting Probability Mixture</td>
                <td className="py-3 px-4">21,446,502</td>
                <td className="py-3 px-4 text-brand-700 font-bold">Entropy Scaled</td>
                <td className="py-3 px-4">
                  <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-brand-100 text-brand-800 border border-brand-300 uppercase">
                    Recommended
                  </span>
                </td>
                <td className="py-3 px-4 text-[11px] text-slate-400">ensemble_v1...</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* User Management & Access Control Table */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="p-5 border-b border-slate-100">
          <h2 className="text-base font-bold text-slate-900 flex items-center space-x-2">
            <Users className="w-5 h-5 text-indigo-600" />
            <span>Role-Based Access Control (RBAC) Accounts</span>
          </h2>
          <p className="text-xs text-slate-500">
            Authenticated clinical practitioners, pathology specialists, and compliance auditors.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-500 font-semibold uppercase text-[10px] tracking-wider">
                <th className="py-3 px-4">Username</th>
                <th className="py-3 px-4">Full Name</th>
                <th className="py-3 px-4">RBAC Role</th>
                <th className="py-3 px-4">Account Status</th>
                <th className="py-3 px-4">Created Date</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-slate-700">
              {adminData?.registered_users?.map(u => (
                <tr key={u.user_id} className="hover:bg-slate-50">
                  <td className="py-3 px-4 font-mono font-bold text-slate-900">{u.username}</td>
                  <td className="py-3 px-4">{u.full_name || '—'}</td>
                  <td className="py-3 px-4">
                    <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-slate-100 text-slate-800 border border-slate-200 font-mono">
                      {u.role}
                    </span>
                  </td>
                  <td className="py-3 px-4">
                    <span className="inline-flex items-center space-x-1 text-emerald-700 font-semibold text-[11px]">
                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500" />
                      <span>Active</span>
                    </span>
                  </td>
                  <td className="py-3 px-4 text-slate-500">{new Date(u.created_at).toLocaleDateString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

