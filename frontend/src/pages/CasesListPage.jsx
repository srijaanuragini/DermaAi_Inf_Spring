import React, { useState, useEffect } from 'react';
import { FolderGit2, RefreshCw, Eye, Calendar, User, AlertCircle, PlusCircle } from 'lucide-react';
import { api } from '../services/api';
import { StatusBadge } from '../components/StatusBadge';

export function CasesListPage({ onSelectCase, onNewUpload }) {
  const [cases, setCases] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const fetchCases = () => {
    setLoading(true);
    setError('');
    api.listCases(1, 50)
      .then(res => {
        setCases(res.cases || []);
        setLoading(false);
      })
      .catch(err => {
        setError(err.message || 'Failed to load case records.');
        setLoading(false);
      });
  };

  useEffect(() => {
    fetchCases();
  }, []);

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900 tracking-tight">
            Clinical Case Repository
          </h1>
          <p className="text-sm text-slate-500 mt-1">
            Registered clinical encounters and dermatological lesion image records.
          </p>
        </div>

        <div className="flex items-center space-x-2">
          <button
            onClick={fetchCases}
            disabled={loading}
            className="px-3.5 py-2 text-xs font-semibold text-slate-700 bg-white hover:bg-slate-100 border border-slate-300 rounded-xl transition-colors flex items-center space-x-1.5 shadow-sm"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            <span>Refresh</span>
          </button>
          <button
            onClick={onNewUpload}
            className="px-4 py-2 text-xs font-semibold text-white bg-brand-600 hover:bg-brand-700 rounded-xl transition-colors flex items-center space-x-1.5 shadow-sm"
          >
            <PlusCircle className="w-4 h-4" />
            <span>New Case</span>
          </button>
        </div>
      </div>

      {error && (
        <div className="p-4 bg-rose-50 border border-rose-200 rounded-xl flex items-center space-x-3 text-xs text-rose-800">
          <AlertCircle className="w-4 h-4 text-rose-600 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {loading ? (
        <div className="bg-white rounded-2xl border border-slate-200 p-12 text-center space-y-3">
          <RefreshCw className="w-8 h-8 text-brand-600 animate-spin mx-auto" />
          <p className="text-xs text-slate-500 font-medium">Loading clinical case registry...</p>
        </div>
      ) : cases.length === 0 ? (
        <div className="bg-white rounded-2xl border border-slate-200 p-12 text-center space-y-4">
          <FolderGit2 className="w-12 h-12 text-slate-300 mx-auto" />
          <div>
            <h3 className="text-base font-semibold text-slate-800">No Cases Ingested Yet</h3>
            <p className="text-xs text-slate-500 mt-1 max-w-sm mx-auto">
              Upload your first dermatological photograph to initiate an automated case record.
            </p>
          </div>
          <button
            onClick={onNewUpload}
            className="px-4 py-2 text-xs font-semibold text-white bg-brand-600 hover:bg-brand-700 rounded-xl shadow-sm"
          >
            Upload Lesion Image
          </button>
        </div>
      ) : (
        <div className="bg-white rounded-2xl border border-slate-200 overflow-hidden shadow-sm">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 border-b border-slate-200 text-slate-500 uppercase font-semibold text-[11px]">
                <tr>
                  <th className="py-3.5 px-4">Case Number</th>
                  <th className="py-3.5 px-4">Patient Code</th>
                  <th className="py-3.5 px-4">Status</th>
                  <th className="py-3.5 px-4">Photos</th>
                  <th className="py-3.5 px-4">Created Date</th>
                  <th className="py-3.5 px-4 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-slate-700 font-medium">
                {cases.map((c) => (
                  <tr key={c.case_id} className="hover:bg-slate-50/75 transition-colors">
                    <td className="py-3.5 px-4 font-mono font-bold text-brand-700">
                      {c.case_number}
                    </td>
                    <td className="py-3.5 px-4 font-mono text-slate-600">
                      {c.patient_pseudo_id}
                    </td>
                    <td className="py-3.5 px-4">
                      <StatusBadge status={c.current_status} />
                    </td>
                    <td className="py-3.5 px-4">
                      {c.images?.length || 0} photo(s)
                    </td>
                    <td className="py-3.5 px-4 text-slate-500">
                      {new Date(c.created_at).toLocaleDateString()}
                    </td>
                    <td className="py-3.5 px-4 text-right">
                      <button
                        onClick={() => onSelectCase(c.case_id)}
                        className="inline-flex items-center space-x-1 text-xs font-semibold text-brand-600 hover:text-brand-800 bg-brand-50 hover:bg-brand-100 px-3 py-1.5 rounded-lg border border-brand-200 transition-colors"
                      >
                        <Eye className="w-3.5 h-3.5" />
                        <span>View</span>
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

