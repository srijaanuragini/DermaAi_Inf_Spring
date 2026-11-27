import React, { useState, useEffect } from 'react';
import {
  User,
  Heart,
  PlusCircle,
  FileText,
  Download,
  AlertTriangle,
  CheckCircle2,
  Clock,
  Sparkles,
  Info,
  ChevronRight,
  ShieldAlert,
  Camera,
  Activity,
  Calendar,
  ExternalLink
} from 'lucide-react';
import { api } from '../services/api';
import { StatusBadge } from '../components/StatusBadge';

export function UserDashboard({ onSelectCase, onNewUpload }) {
  const [cases, setCases] = useState([]);
  const [loading, setLoading] = useState(true);
  const [downloadingId, setDownloadingId] = useState(null);
  const [activeTab, setActiveTab] = useState('cases'); // 'cases' | 'guide'

  useEffect(() => {
    fetchMyCases();
  }, []);

  const fetchMyCases = () => {
    setLoading(true);
    api.listCases(1, 20)
      .then(data => {
        setCases(data.cases || []);
        setLoading(false);
      })
      .catch(() => {
        setLoading(false);
      });
  };

  const handleDownloadPdf = async (e, caseId) => {
    e.stopPropagation();
    setDownloadingId(caseId);
    try {
      await api.downloadCaseReport(caseId);
    } catch (err) {
      alert(`Download error: ${err.message}`);
    } finally {
      setDownloadingId(null);
    }
  };

  const analyzedCount = cases.filter(c => c.current_status === 'ANALYZED' || c.current_status === 'REVIEWED').length;
  const pendingCount = cases.length - analyzedCount;

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      {/* Patient Portal Welcome Banner */}
      <div className="bg-gradient-to-r from-teal-900 via-brand-900 to-indigo-950 rounded-2xl p-6 text-white shadow-md relative overflow-hidden">
        <div className="relative z-10 flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
          <div className="space-y-1">
            <div className="flex items-center space-x-2">
              <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-teal-500/30 text-teal-300 border border-teal-400/30 uppercase tracking-wider">
                Patient & Self-Check Portal
              </span>
              <span className="text-xs text-slate-300 font-mono">My Skin Health Record</span>
            </div>
            <h1 className="text-2xl font-bold tracking-tight">Personal Dermatology & Skin Lesion Dashboard</h1>
            <p className="text-xs text-slate-200 max-w-2xl">
              Monitor your submitted skin spots, track AI diagnostic assessments, review clinical dermatologist sign-offs, and learn early melanoma detection signs.
            </p>
          </div>

          <button
            onClick={onNewUpload}
            className="inline-flex items-center space-x-2 px-4 py-2.5 rounded-xl text-xs font-bold bg-white text-brand-950 hover:bg-teal-50 shadow-lg shadow-black/20 transition-all hover:scale-[1.02] whitespace-nowrap"
          >
            <Camera className="w-4 h-4 text-teal-600" />
            <span>Check a New Spot</span>
          </button>
        </div>
      </div>

      {/* Overview Stats Bar */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm flex items-center space-x-3">
          <div className="p-2.5 bg-teal-50 text-teal-700 rounded-lg">
            <Activity className="w-5 h-5" />
          </div>
          <div>
            <span className="text-[10px] uppercase font-bold text-slate-400 tracking-wider block">Submitted Checks</span>
            <span className="text-xl font-bold text-slate-900">{cases.length}</span>
          </div>
        </div>

        <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm flex items-center space-x-3">
          <div className="p-2.5 bg-brand-50 text-brand-700 rounded-lg">
            <CheckCircle2 className="w-5 h-5" />
          </div>
          <div>
            <span className="text-[10px] uppercase font-bold text-slate-400 tracking-wider block">Analyzed by AI</span>
            <span className="text-xl font-bold text-slate-900">{analyzedCount}</span>
          </div>
        </div>

        <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm flex items-center space-x-3">
          <div className="p-2.5 bg-amber-50 text-amber-700 rounded-lg">
            <Clock className="w-5 h-5" />
          </div>
          <div>
            <span className="text-[10px] uppercase font-bold text-slate-400 tracking-wider block">Pending Review</span>
            <span className="text-xl font-bold text-slate-900">{pendingCount}</span>
          </div>
        </div>
      </div>

      {/* Tabs */}
      <div className="flex border-b border-slate-200 space-x-4">
        <button
          onClick={() => setActiveTab('cases')}
          className={`pb-2.5 text-xs font-bold flex items-center space-x-1.5 transition-colors border-b-2 ${
            activeTab === 'cases'
              ? 'border-brand-600 text-brand-700'
              : 'border-transparent text-slate-500 hover:text-slate-800'
          }`}
        >
          <FileText className="w-4 h-4" />
          <span>My Skin Records ({cases.length})</span>
        </button>

        <button
          onClick={() => setActiveTab('guide')}
          className={`pb-2.5 text-xs font-bold flex items-center space-x-1.5 transition-colors border-b-2 ${
            activeTab === 'guide'
              ? 'border-brand-600 text-brand-700'
              : 'border-transparent text-slate-500 hover:text-slate-800'
          }`}
        >
          <Info className="w-4 h-4" />
          <span>ABCDE Melanoma Self-Check Guide</span>
        </button>
      </div>

      {/* Tab 1: My Skin Cases */}
      {activeTab === 'cases' && (
        <div className="space-y-4">
          {loading ? (
            <div className="bg-white p-12 text-center rounded-2xl border border-slate-200 text-slate-400">
              <Clock className="w-6 h-6 animate-spin mx-auto mb-2 text-brand-600" />
              <p className="text-xs">Loading your personal skin health records...</p>
            </div>
          ) : cases.length === 0 ? (
            <div className="bg-white p-12 text-center rounded-2xl border border-slate-200 space-y-3">
              <Camera className="w-10 h-10 mx-auto text-slate-300" />
              <h3 className="text-sm font-bold text-slate-800">No Skin Checks Recorded Yet</h3>
              <p className="text-xs text-slate-500 max-w-sm mx-auto">
                Take or upload a clear, focused photograph of a mole or skin spot you would like evaluated by our clinical AI system.
              </p>
              <button
                onClick={onNewUpload}
                className="px-4 py-2 rounded-xl text-xs font-semibold bg-brand-600 text-white hover:bg-brand-700"
              >
                Start First Skin Check
              </button>
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {cases.map((c) => (
                <div
                  key={c.case_id}
                  onClick={() => onSelectCase(c.case_id)}
                  className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm hover:shadow-md hover:border-brand-300 transition-all cursor-pointer space-y-3"
                >
                  <div className="flex justify-between items-start">
                    <div>
                      <span className="font-mono text-xs font-bold text-brand-800">{c.case_number}</span>
                      <span className="text-[11px] text-slate-400 block mt-0.5 flex items-center space-x-1">
                        <Calendar className="w-3 h-3 text-slate-400" />
                        <span>{new Date(c.created_at).toLocaleDateString()}</span>
                      </span>
                    </div>
                    <StatusBadge status={c.current_status} />
                  </div>

                  <div className="text-xs text-slate-600 space-y-1">
                    <p>
                      Attending Physician: <strong className="text-slate-800">{c.clinician_username}</strong>
                    </p>
                    {c.clinical_notes && (
                      <p className="text-[11px] text-slate-500 line-clamp-2 italic">
                        "{c.clinical_notes}"
                      </p>
                    )}
                  </div>

                  <div className="pt-2 border-t border-slate-100 flex justify-between items-center text-xs">
                    <span className="text-brand-600 font-semibold flex items-center space-x-1 hover:underline">
                      <span>Inspect Details</span>
                      <ChevronRight className="w-3.5 h-3.5" />
                    </span>

                    <button
                      type="button"
                      onClick={(e) => handleDownloadPdf(e, c.case_id)}
                      disabled={downloadingId === c.case_id}
                      className="inline-flex items-center space-x-1 text-slate-600 hover:text-slate-900 bg-slate-50 hover:bg-slate-100 px-2.5 py-1.5 rounded-lg border border-slate-200 transition-colors"
                      title="Download PDF Diagnostic Report"
                    >
                      <Download className={`w-3.5 h-3.5 ${downloadingId === c.case_id ? 'animate-bounce text-brand-600' : ''}`} />
                      <span>{downloadingId === c.case_id ? 'Building...' : 'PDF Report'}</span>
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Tab 2: ABCDE Guide */}
      {activeTab === 'guide' && (
        <div className="bg-white rounded-2xl border border-slate-200 p-6 space-y-6">
          <div>
            <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-amber-100 text-amber-800 uppercase tracking-wider">
              Clinical Patient Education
            </span>
            <h2 className="text-lg font-bold text-slate-900 mt-1">The ABCDE Rule for Skin Cancer & Melanoma Screening</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Use these five clinical characteristics when examining moles or spots on your body between regular physician visits.
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-5 gap-4">
            <div className="p-4 rounded-xl border border-slate-200 bg-slate-50 space-y-2">
              <div className="w-8 h-8 rounded-lg bg-brand-600 text-white flex items-center justify-center font-bold text-sm">
                A
              </div>
              <h4 className="font-bold text-xs text-slate-900">Asymmetry</h4>
              <p className="text-[11px] text-slate-600">
                One half of the spot does not match the other half in contour or shape.
              </p>
            </div>

            <div className="p-4 rounded-xl border border-slate-200 bg-slate-50 space-y-2">
              <div className="w-8 h-8 rounded-lg bg-indigo-600 text-white flex items-center justify-center font-bold text-sm">
                B
              </div>
              <h4 className="font-bold text-xs text-slate-900">Border</h4>
              <p className="text-[11px] text-slate-600">
                Edges are irregular, ragged, notched, blurred, or poorly demarcated.
              </p>
            </div>

            <div className="p-4 rounded-xl border border-slate-200 bg-slate-50 space-y-2">
              <div className="w-8 h-8 rounded-lg bg-purple-600 text-white flex items-center justify-center font-bold text-sm">
                C
              </div>
              <h4 className="font-bold text-xs text-slate-900">Color</h4>
              <p className="text-[11px] text-slate-600">
                Color varies with shades of tan, brown, black, white, red, or blue.
              </p>
            </div>

            <div className="p-4 rounded-xl border border-slate-200 bg-slate-50 space-y-2">
              <div className="w-8 h-8 rounded-lg bg-rose-600 text-white flex items-center justify-center font-bold text-sm">
                D
              </div>
              <h4 className="font-bold text-xs text-slate-900">Diameter</h4>
              <p className="text-[11px] text-slate-600">
                Spot is larger than 6 mm across (approx. size of a pencil eraser).
              </p>
            </div>

            <div className="p-4 rounded-xl border border-slate-200 bg-slate-50 space-y-2">
              <div className="w-8 h-8 rounded-lg bg-emerald-600 text-white flex items-center justify-center font-bold text-sm">
                E
              </div>
              <h4 className="font-bold text-xs text-slate-900">Evolving</h4>
              <p className="text-[11px] text-slate-600">
                The mole is changing in size, shape, color, elevation, itchiness, or bleeding.
              </p>
            </div>
          </div>

          <div className="p-4 rounded-xl bg-teal-50 border border-teal-200 text-xs text-teal-900 flex items-start space-x-3">
            <Info className="w-5 h-5 text-teal-700 shrink-0 mt-0.5" />
            <div>
              <strong className="block font-semibold">How to Take Clear Clinical Photos with Your Phone:</strong>
              <p className="text-teal-800 mt-0.5">
                Ensure natural daylight illumination. Hold your device steady 10 to 15 cm from the lesion. Avoid heavy flash reflections, and make sure the camera autofocuses cleanly on the lesion borders.
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
