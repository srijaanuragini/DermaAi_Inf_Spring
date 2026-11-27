import React from 'react';
import { Activity, MapPin, Ruler, FileText, CheckSquare } from 'lucide-react';

const ANATOMICAL_REGIONS = [
  'UNSPECIFIED',
  'FACE',
  'NOSE',
  'EAR',
  'SCALP',
  'NECK',
  'FOREARM',
  'UPPER_ARM',
  'HAND',
  'CHEST',
  'ABDOMEN',
  'BACK',
  'THIGH',
  'LOWER_LEG',
  'FOOT'
];

export function ClinicalForm({ formData, onChange, disabled }) {
  const handleInputChange = (e) => {
    const { name, value, type, checked } = e.target;
    onChange({
      ...formData,
      [name]: type === 'checkbox' ? checked : value
    });
  };

  return (
    <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-sm space-y-5">
      <div className="flex items-center space-x-2 pb-3 border-b border-slate-100">
        <Activity className="w-5 h-5 text-brand-600" />
        <h3 className="text-base font-semibold text-slate-800">
          Clinical Encounter & Lesion Metadata
        </h3>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* Anatomical Region */}
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1.5 flex items-center space-x-1">
            <MapPin className="w-3.5 h-3.5 text-slate-500" />
            <span>Anatomical Region</span>
          </label>
          <select
            name="anatomical_region"
            value={formData.anatomical_region}
            onChange={handleInputChange}
            disabled={disabled}
            className="w-full text-sm border border-slate-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-brand-500 focus:border-brand-500 disabled:bg-slate-100"
          >
            {ANATOMICAL_REGIONS.map((region) => (
              <option key={region} value={region}>
                {region.replace('_', ' ')}
              </option>
            ))}
          </select>
        </div>

        {/* Lesion Diameter */}
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1.5 flex items-center space-x-1">
            <Ruler className="w-3.5 h-3.5 text-slate-500" />
            <span>Measured Diameter (mm)</span>
          </label>
          <input
            type="number"
            step="0.1"
            min="0.1"
            max="300"
            name="diameter_mm"
            placeholder="e.g. 12.5"
            value={formData.diameter_mm}
            onChange={handleInputChange}
            disabled={disabled}
            className="w-full text-sm border border-slate-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-brand-500 focus:border-brand-500 disabled:bg-slate-100"
          />
        </div>

        {/* Optional Custom Patient Pseudo ID */}
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1.5">
            Patient Pseudo-ID <span className="font-normal text-slate-400">(Optional)</span>
          </label>
          <input
            type="text"
            name="patient_pseudo_id"
            placeholder="Auto-generated if empty (e.g. PAT-1516)"
            value={formData.patient_pseudo_id}
            onChange={handleInputChange}
            disabled={disabled}
            className="w-full text-sm border border-slate-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-brand-500 focus:border-brand-500 disabled:bg-slate-100"
          />
        </div>

        {/* Optional Custom Case Number */}
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1.5">
            Case Number <span className="font-normal text-slate-400">(Optional)</span>
          </label>
          <input
            type="text"
            name="case_number"
            placeholder="Auto-generated if empty (e.g. CAS-2026-0042)"
            value={formData.case_number}
            onChange={handleInputChange}
            disabled={disabled}
            className="w-full text-sm border border-slate-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-brand-500 focus:border-brand-500 disabled:bg-slate-100"
          />
        </div>
      </div>

      {/* ABCDE Symptoms Checklist */}
      <div>
        <label className="block text-xs font-semibold text-slate-600 mb-2 flex items-center space-x-1">
          <CheckSquare className="w-3.5 h-3.5 text-slate-500" />
          <span>Clinical ABCDE Checklist & Observed Signs</span>
        </label>
        <div className="grid grid-cols-2 md:grid-cols-3 gap-2.5 p-3.5 bg-slate-50 border border-slate-200 rounded-lg">
          <label className="flex items-center space-x-2 text-xs text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              name="elevation"
              checked={formData.elevation}
              onChange={handleInputChange}
              disabled={disabled}
              className="rounded text-brand-600 focus:ring-brand-500 w-4 h-4"
            />
            <span>Elevated / Palpable</span>
          </label>

          <label className="flex items-center space-x-2 text-xs text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              name="itch"
              checked={formData.itch}
              onChange={handleInputChange}
              disabled={disabled}
              className="rounded text-brand-600 focus:ring-brand-500 w-4 h-4"
            />
            <span>Pruritic (Itchy)</span>
          </label>

          <label className="flex items-center space-x-2 text-xs text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              name="grew"
              checked={formData.grew}
              onChange={handleInputChange}
              disabled={disabled}
              className="rounded text-brand-600 focus:ring-brand-500 w-4 h-4"
            />
            <span>Recent Enlargement</span>
          </label>

          <label className="flex items-center space-x-2 text-xs text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              name="changed"
              checked={formData.changed}
              onChange={handleInputChange}
              disabled={disabled}
              className="rounded text-brand-600 focus:ring-brand-500 w-4 h-4"
            />
            <span>Border / Color Change</span>
          </label>

          <label className="flex items-center space-x-2 text-xs text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              name="bleed"
              checked={formData.bleed}
              onChange={handleInputChange}
              disabled={disabled}
              className="rounded text-brand-600 focus:ring-brand-500 w-4 h-4"
            />
            <span>Spontaneous Bleeding</span>
          </label>

          <label className="flex items-center space-x-2 text-xs text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              name="hurt"
              checked={formData.hurt}
              onChange={handleInputChange}
              disabled={disabled}
              className="rounded text-brand-600 focus:ring-brand-500 w-4 h-4"
            />
            <span>Pain / Tenderness</span>
          </label>
        </div>
      </div>

      {/* Clinical Notes */}
      <div>
        <label className="block text-xs font-semibold text-slate-600 mb-1.5 flex items-center space-x-1">
          <FileText className="w-3.5 h-3.5 text-slate-500" />
          <span>Clinical Observations & Diagnostic Notes</span>
        </label>
        <textarea
          name="clinical_notes"
          rows="3"
          placeholder="e.g. Asymmetrical pigmented plaque on left forearm exhibiting recent border irregularity..."
          value={formData.clinical_notes}
          onChange={handleInputChange}
          disabled={disabled}
          className="w-full text-sm border border-slate-300 rounded-lg p-3 bg-white focus:outline-none focus:ring-2 focus:ring-brand-500 focus:border-brand-500 disabled:bg-slate-100"
        />
      </div>
    </div>
  );
}

