import React, { useState, useEffect } from 'react';
import {
  ShieldAlert,
  Stethoscope,
  FolderGit2,
  Activity,
  User,
  LogOut,
  CheckCircle,
  ExternalLink,
  Layers,
  ShieldCheck,
  LayoutDashboard,
  Heart
} from 'lucide-react';
import { api } from '../services/api';
import { authService } from '../services/auth';

export function Layout({ currentView, onNavigate, children }) {
  const [currentUser, setCurrentUser] = useState(authService.getUser() || {
    username: 'dr_smith',
    fullName: 'Dr. Sarah Smith',
    role: 'CLINICIAN'
  });
  const [serverHealth, setServerHealth] = useState({ status: 'checking', database: 'checking' });

  useEffect(() => {
    api.getHealth()
      .then(res => setServerHealth(res))
      .catch(() => setServerHealth({ status: 'offline', database: 'disconnected' }));
  }, []);

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-800">
      {/* Top Clinical Header Shell */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-40 shadow-sm">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
          {/* Logo & Clinical System Identification */}
          <div className="flex items-center space-x-3 cursor-pointer" onClick={() => onNavigate('dashboard')}>
            <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-brand-700 to-brand-500 flex items-center justify-center text-white shadow-md shadow-brand-500/20">
              <Stethoscope className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center space-x-2">
                <span className="text-lg font-bold text-slate-900 tracking-tight">DermAI</span>
                <span className="text-[10px] font-bold bg-brand-100 text-brand-700 px-1.5 py-0.5 rounded tracking-wide uppercase">
                  CDSS v2.0
                </span>
              </div>
              <p className="text-[11px] text-slate-500 hidden sm:block">
                Dermatological Clinical Decision Support System
              </p>
            </div>
          </div>

          {/* Navigation Items */}
          <nav className="flex items-center space-x-1 sm:space-x-1.5">
            <button
              onClick={() => onNavigate('dashboard')}
              className={`px-2.5 py-1.5 text-xs font-semibold rounded-lg transition-colors flex items-center space-x-1.5 ${
                currentView === 'dashboard'
                  ? 'bg-brand-50 text-brand-700 border border-brand-200 shadow-sm'
                  : 'text-slate-600 hover:bg-slate-100'
              }`}
            >
              <LayoutDashboard className="w-4 h-4" />
              <span>Triage Queue</span>
            </button>

            <button
              onClick={() => onNavigate('upload')}
              className={`px-2.5 py-1.5 text-xs font-semibold rounded-lg transition-colors flex items-center space-x-1.5 ${
                currentView === 'upload'
                  ? 'bg-brand-50 text-brand-700 border border-brand-200 shadow-sm'
                  : 'text-slate-600 hover:bg-slate-100'
              }`}
            >
              <Activity className="w-4 h-4" />
              <span>Ingest Lesion</span>
            </button>

            <button
              onClick={() => onNavigate('patient')}
              className={`px-2.5 py-1.5 text-xs font-semibold rounded-lg transition-colors flex items-center space-x-1.5 ${
                currentView === 'patient'
                  ? 'bg-teal-50 text-teal-700 border border-teal-200 shadow-sm'
                  : 'text-slate-600 hover:bg-slate-100'
              }`}
            >
              <Heart className="w-4 h-4 text-teal-600" />
              <span>Patient Portal</span>
            </button>

            <button
              onClick={() => onNavigate('cases')}
              className={`px-2.5 py-1.5 text-xs font-semibold rounded-lg transition-colors flex items-center space-x-1.5 ${
                currentView === 'cases'
                  ? 'bg-brand-50 text-brand-700 border border-brand-200 shadow-sm'
                  : 'text-slate-600 hover:bg-slate-100'
              }`}
            >
              <FolderGit2 className="w-4 h-4" />
              <span>Case Records</span>
            </button>

            <button
              onClick={() => onNavigate('compare')}
              className={`px-2.5 py-1.5 text-xs font-semibold rounded-lg transition-colors flex items-center space-x-1.5 ${
                currentView === 'compare'
                  ? 'bg-brand-50 text-brand-700 border border-brand-200 shadow-sm'
                  : 'text-slate-600 hover:bg-slate-100'
              }`}
            >
              <Layers className="w-4 h-4" />
              <span>Compare</span>
            </button>

            <button
              onClick={() => onNavigate('admin')}
              className={`px-2.5 py-1.5 text-xs font-semibold rounded-lg transition-colors flex items-center space-x-1.5 ${
                currentView === 'admin'
                  ? 'bg-indigo-50 text-indigo-700 border border-indigo-200 shadow-sm'
                  : 'text-slate-600 hover:bg-slate-100'
              }`}
            >
              <ShieldCheck className="w-4 h-4" />
              <span>Governance</span>
            </button>

            <a
              href="http://localhost:8000/docs"
              target="_blank"
              rel="noreferrer"
              className="px-2.5 py-1.5 text-xs font-medium text-slate-500 hover:text-slate-800 hover:bg-slate-100 rounded-lg transition-colors hidden xl:flex items-center space-x-1"
            >
              <span>API Specs</span>
              <ExternalLink className="w-3 h-3" />
            </a>
          </nav>

          {/* Clinician Profile & Server Status */}
          <div className="flex items-center space-x-3">
            {/* System Health Dot */}
            <div className="hidden lg:flex items-center space-x-1.5 text-xs text-slate-500 bg-slate-100 px-2.5 py-1 rounded-full border border-slate-200">
              <span className={`w-2 h-2 rounded-full ${serverHealth.status === 'healthy' ? 'bg-emerald-500' : 'bg-amber-500 animate-pulse'}`} />
              <span className="capitalize">{serverHealth.status === 'healthy' ? 'API Online' : 'Connecting...'}</span>
            </div>

            {/* Clinician Pill */}
            <div className="flex items-center space-x-2 bg-slate-50 border border-slate-200 px-3 py-1.5 rounded-lg text-xs">
              <div className="w-6 h-6 rounded-full bg-brand-600 text-white flex items-center justify-center font-bold text-[10px]">
                {currentUser.username.substring(0, 2).toUpperCase()}
              </div>
              <div className="hidden sm:block text-left">
                <span className="font-semibold text-slate-800 block text-xs leading-none">
                  {currentUser.fullName || currentUser.username}
                </span>
                <span className="text-[10px] text-slate-400 font-mono leading-none">
                  {currentUser.role}
                </span>
              </div>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content Area */}
      <main className="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {children}
      </main>

      {/* Clinical Footer */}
      <footer className="bg-white border-t border-slate-200 py-6 mt-auto">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between text-xs text-slate-500 space-y-2 sm:space-y-0">
          <div className="flex items-center space-x-2">
            <span className="font-semibold text-slate-700">DermAI CDSS</span>
            <span>•</span>
            <span>PAD-UFES-20 Clinical Protocol</span>
            <span>•</span>
            <span className="text-emerald-700 bg-emerald-50 px-2 py-0.5 rounded border border-emerald-200 text-[11px]">
              HIPAA / LGPD De-identified
            </span>
          </div>
          <div>
            Model Lineage: <span className="font-mono text-slate-700">v1.0.0-effnetb4</span>
          </div>
        </div>
      </footer>
    </div>
  );
}

