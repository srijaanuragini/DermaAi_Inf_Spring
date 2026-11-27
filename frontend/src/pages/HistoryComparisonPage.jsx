import React, { useState, useEffect } from 'react';
import {
  Search,
  Filter,
  Layers,
  ArrowLeft,
  Calendar,
  AlertTriangle,
  CheckCircle,
  FileImage,
  RefreshCw,
  ExternalLink,
  SlidersHorizontal,
  ChevronRight,
  ShieldCheck,
  X
} from 'lucide-react';
import { api } from '../services/api';
import { StatusBadge } from '../components/StatusBadge';

export function HistoryComparisonPage({ onSelectCase, onNewUpload }) {
  const [cases, setCases] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [searchTerm, setSearchTerm] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [selectedCaseIds, setSelectedCaseIds] = useState([]);
  const [comparing, setComparing] = useState(false);
  const [comparisonDetails, setComparisonDetails] = useState([]);
  const [comparisonLoading, setComparisonLoading] = useState(false);

  const fetchCases = () => {
    setLoading(true);
    setError('');
    api.listCases(1, 50, statusFilter || null)
      .then(data => {
        setCases(data.cases || []);
        setLoading(false);
      })
      .catch(err => {
        setError(err.message || 'Failed to fetch case history.');
        setLoading(false);
      });
  };

  useEffect(() => {
    fetchCases();
  }, [statusFilter]);

  const toggleSelectCase = (id) => {
    setSelectedCaseIds(prev =>
      prev.includes(id) ? prev.filter(cId => cId !== id) : [...prev, id]
    );
  };

  const handleStartComparison = async () => {
    if (selectedCaseIds.length < 2) {
      alert('Please select at least 2 cases to compare side-by-side.');
      return;
    }
    setComparing(true);
    setComparisonLoading(true);
    try {
      const details = await Promise.all(selectedCaseIds.map(id => api.getCase(id)));
      setComparisonDetails(details);
    } catch (err) {
      alert(`Failed to load comparison records: ${err.message}`);
      setComparing(false);
    } finally {
      setComparisonLoading(false);
    }
  };

  const filteredCases = cases.filter(c => {
    const term = searchTerm.toLowerCase();
    const matchNum = c.case_number.toLowerCase().includes(term);
    const matchPat = (c.patient_pseudo_id || '').toLowerCase().includes(term);
    return matchNum || matchPat;
  });

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
        <div>
          <span className="text-xs font-bold uppercase tracking-wider text-brand-600 block">
            Longitudinal Archives & Cross-Case Evaluation
          </span>
          <h1 className="text-2xl font-bold text-slate-900 mt-0.5 flex items-center space-x-2">
            <Layers className="w-6 h-6 text-brand-600" />
            <span>Case History & Comparison Studio</span>
          </h1>
          <p className="text-xs text-slate-500 mt-1">
            Search prior patient encounters, inspect longitudinal progression, and compare multi-lesion differential predictions.
          </p>
        </div>

        <div className="flex items-center space-x-2.5">
          {selectedCaseIds.length > 0 && (
            <button
              onClick={handleStartComparison}
              className="inline-flex items-center space-x-1.5 px-4 py-2 bg-brand-600 hover:bg-brand-700 text-white rounded-xl text-xs font-semibold shadow-md shadow-brand-600/20 transition-all hover:scale-[1.02]"
            >
              <SlidersHorizontal className="w-4 h-4" />
              <span>Compare Selected ({selectedCaseIds.length})</span>
            </button>
          )}

          <button
            onClick={fetchCases}
            className="p-2 bg-white border border-slate-200 text-slate-600 hover:text-slate-900 rounded-xl transition-colors"
            title="Refresh List"
          >
            <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

      {/* Comparison Modal / Panel */}
      {comparing && (
        <div className="bg-white rounded-2xl border-2 border-brand-500 shadow-xl p-6 space-y-6 animate-fade-in relative">
          <div className="flex items-center justify-between border-b border-slate-100 pb-4">
            <div>
              <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-brand-100 text-brand-800 uppercase tracking-wider">
                Multi-Encounter Comparison Mode
              </span>
              <h2 className="text-lg font-bold text-slate-900 mt-1">
                Side-by-Side Clinical Case & Prediction Comparison ({comparisonDetails.length} Cases)
              </h2>
            </div>
            <button
              onClick={() => setComparing(false)}
              className="p-2 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100"
            >
              <X className="w-5 h-5" />
            </button>
          </div>

          {comparisonLoading ? (
            <div className="p-12 text-center text-slate-400">
              <RefreshCw className="w-6 h-6 animate-spin mx-auto mb-2 text-brand-600" />
              <span>Loading comparative data records...</span>
            </div>
          ) : (
            <div className={`grid grid-cols-1 md:grid-cols-${Math.min(comparisonDetails.length, 3)} gap-4`}>
              {comparisonDetails.map(c => {
                const primaryImage = c.images && c.images.length > 0 ? c.images[0] : null;

                return (
                  <div key={c.case_id} className="bg-slate-50 rounded-xl border border-slate-200 p-4 space-y-4">
                    <div className="flex justify-between items-start">
                      <div>
                        <span className="text-[10px] font-mono text-slate-400">PATIENT: {c.patient_pseudo_id}</span>
                        <h3 className="font-mono font-bold text-sm text-slate-900">{c.case_number}</h3>
                      </div>
                      <StatusBadge status={c.current_status} />
                    </div>

                    {/* Image Details */}
                    <div className="bg-white p-3 rounded-lg border border-slate-200 space-y-1.5 text-xs">
                      <span className="font-semibold text-slate-700 block text-[11px]">Primary Photographic Record:</span>
                      {primaryImage ? (
                        <div>
                          <p className="font-mono text-[11px] text-brand-700 font-semibold">{primaryImage.original_filename}</p>
                          <p className="text-[10px] text-slate-500">
                            Resolution: {primaryImage.width_pixels}×{primaryImage.height_pixels} px | Blur Score: {primaryImage.laplacian_blur_score}
                          </p>
                        </div>
                      ) : (
                        <p className="text-slate-400 italic">No image file</p>
                      )}
                    </div>

                    {/* Metadata attributes */}
                    <div className="space-y-1 text-xs text-slate-600">
                      <div className="flex justify-between py-1 border-b border-slate-200/60">
                        <span className="text-slate-400">Date Encounter:</span>
                        <span>{new Date(c.created_at).toLocaleDateString()}</span>
                      </div>
                      <div className="flex justify-between py-1 border-b border-slate-200/60">
                        <span className="text-slate-400">Attending Clinician:</span>
                        <span className="font-semibold">{c.clinician_username}</span>
                      </div>
                      <div className="flex justify-between py-1">
                        <span className="text-slate-400">Clinical Status:</span>
                        <span className="font-mono font-bold text-slate-800">{c.current_status}</span>
                      </div>
                    </div>

                    {/* Action */}
                    <button
                      onClick={() => onSelectCase(c.case_id)}
                      className="w-full py-2 bg-brand-600 hover:bg-brand-700 text-white rounded-lg text-xs font-semibold shadow-sm transition-colors"
                    >
                      Open Deep Analysis
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* Filter and Search Bar */}
      <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm flex flex-col sm:flex-row gap-3 items-center justify-between">
        <div className="relative w-full sm:w-80">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
          <input
            type="text"
            placeholder="Search by Case No. or Patient Pseudo-ID..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            className="w-full pl-9 pr-4 py-1.5 text-xs border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-brand-500 text-slate-800"
          />
        </div>

        <div className="flex items-center space-x-2 w-full sm:w-auto justify-end">
          <Filter className="w-3.5 h-3.5 text-slate-400" />
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="text-xs border border-slate-300 rounded-lg px-2.5 py-1.5 bg-white text-slate-700 focus:outline-none focus:ring-2 focus:ring-brand-500"
          >
            <option value="">All Lifecycle Stages</option>
            <option value="DRAFT">DRAFT</option>
            <option value="ANALYZED">ANALYZED</option>
            <option value="REVIEWED">REVIEWED</option>
            <option value="CLOSED">CLOSED</option>
          </select>
        </div>
      </div>

      {/* Cases Table */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-500 font-semibold uppercase text-[10px] tracking-wider">
                <th className="py-3 px-4 w-10 text-center">
                  <input
                    type="checkbox"
                    checked={selectedCaseIds.length > 0 && selectedCaseIds.length === filteredCases.length}
                    onChange={(e) => {
                      if (e.target.checked) {
                        setSelectedCaseIds(filteredCases.map(c => c.case_id));
                      } else {
                        setSelectedCaseIds([]);
                      }
                    }}
                    className="rounded text-brand-600 focus:ring-brand-500"
                  />
                </th>
                <th className="py-3 px-4">Case Identifier</th>
                <th className="py-3 px-4">Patient Pseudo-ID</th>
                <th className="py-3 px-4">Lifecycle Status</th>
                <th className="py-3 px-4">Photographs</th>
                <th className="py-3 px-4">Created Date</th>
                <th className="py-3 px-4 text-right">Inspect</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-slate-700">
              {loading ? (
                <tr>
                  <td colSpan="7" className="py-12 text-center text-slate-400">
                    <RefreshCw className="w-6 h-6 animate-spin mx-auto mb-2 text-brand-600" />
                    <span>Loading encounter records...</span>
                  </td>
                </tr>
              ) : filteredCases.length === 0 ? (
                <tr>
                  <td colSpan="7" className="py-12 text-center text-slate-400 italic">
                    No cases match the query.
                  </td>
                </tr>
              ) : (
                filteredCases.map(c => {
                  const isChecked = selectedCaseIds.includes(c.case_id);

                  return (
                    <tr
                      key={c.case_id}
                      className={`hover:bg-slate-50/70 transition-colors cursor-pointer ${
                        isChecked ? 'bg-brand-50/40' : ''
                      }`}
                      onClick={() => onSelectCase(c.case_id)}
                    >
                      <td className="py-3 px-4 text-center" onClick={(e) => e.stopPropagation()}>
                        <input
                          type="checkbox"
                          checked={isChecked}
                          onChange={() => toggleSelectCase(c.case_id)}
                          className="rounded text-brand-600 focus:ring-brand-500"
                        />
                      </td>
                      <td className="py-3 px-4 font-mono font-bold text-slate-900">
                        {c.case_number}
                      </td>
                      <td className="py-3 px-4 font-mono text-slate-600">{c.patient_pseudo_id}</td>
                      <td className="py-3 px-4">
                        <StatusBadge status={c.current_status} />
                      </td>
                      <td className="py-3 px-4">
                        <span className="font-semibold text-slate-700">
                          {c.images?.length || 0} image(s)
                        </span>
                      </td>
                      <td className="py-3 px-4 text-slate-500">
                        {new Date(c.created_at).toLocaleDateString()}
                      </td>
                      <td className="py-3 px-4 text-right">
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectCase(c.case_id);
                          }}
                          className="inline-flex items-center space-x-1 text-brand-600 hover:text-brand-800 font-semibold text-xs"
                        >
                          <span>Open</span>
                          <ChevronRight className="w-3.5 h-3.5" />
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

