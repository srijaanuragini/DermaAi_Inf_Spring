import React from 'react';

export function StatusBadge({ status }) {
  const normalized = (status || 'UNKNOWN').toUpperCase();

  const styles = {
    UPLOADED: 'bg-blue-50 text-blue-700 border-blue-200',
    SUBMITTED: 'bg-indigo-50 text-indigo-700 border-indigo-200',
    PROCESSING: 'bg-amber-50 text-amber-700 border-amber-200 animate-pulse',
    COMPLETED: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    FAILED: 'bg-rose-50 text-rose-700 border-rose-200',
    DRAFT: 'bg-slate-50 text-slate-700 border-slate-200'
  };

  const currentStyle = styles[normalized] || 'bg-slate-50 text-slate-600 border-slate-200';

  return (
    <span className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold border ${currentStyle}`}>
      <span className="w-1.5 h-1.5 rounded-full mr-1.5 bg-current opacity-70"></span>
      {normalized}
    </span>
  );
}

