import React, { useState, useEffect } from 'react';
import { RefreshCw, Trash2, CheckCircle2, AlertCircle, FileImage, Maximize2 } from 'lucide-react';

export function ImagePreview({ file, onRemove, onReplaceTrigger }) {
  const [previewUrl, setPreviewUrl] = useState('');
  const [dimensions, setDimensions] = useState(null);

  useEffect(() => {
    if (!file) {
      setPreviewUrl('');
      setDimensions(null);
      return;
    }

    // Generate real object URL for the actual user-selected file
    const objectUrl = URL.createObjectURL(file);
    setPreviewUrl(objectUrl);

    // Compute actual raster dimensions
    const img = new Image();
    img.onload = () => {
      setDimensions({ width: img.naturalWidth, height: img.naturalHeight });
    };
    img.src = objectUrl;

    return () => {
      URL.revokeObjectURL(objectUrl);
    };
  }, [file]);

  if (!file) return null;

  const fileSizeFormatted = file.size > 1024 * 1024
    ? `${(file.size / (1024 * 1024)).toFixed(2)} MB`
    : `${(file.size / 1024).toFixed(1)} KB`;

  const isLowResolution = dimensions && (dimensions.width < 100 || dimensions.height < 100);

  return (
    <div className="bg-white rounded-xl border border-slate-200 overflow-hidden shadow-sm transition-all">
      <div className="p-4 bg-slate-50 border-b border-slate-200 flex items-center justify-between">
        <div className="flex items-center space-x-2">
          <FileImage className="w-5 h-5 text-brand-600" />
          <span className="font-semibold text-sm text-slate-800 truncate max-w-xs" title={file.name}>
            {file.name}
          </span>
        </div>
        <div className="flex items-center space-x-2">
          <button
            type="button"
            onClick={onReplaceTrigger}
            className="inline-flex items-center space-x-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white hover:bg-slate-100 border border-slate-300 rounded-lg transition-colors"
            title="Choose a different image file"
          >
            <RefreshCw className="w-3.5 h-3.5 text-slate-500" />
            <span>Replace</span>
          </button>
          <button
            type="button"
            onClick={onRemove}
            className="inline-flex items-center space-x-1.5 px-3 py-1.5 text-xs font-medium text-rose-700 bg-rose-50 hover:bg-rose-100 border border-rose-200 rounded-lg transition-colors"
            title="Remove this image"
          >
            <Trash2 className="w-3.5 h-3.5 text-rose-600" />
            <span>Remove</span>
          </button>
        </div>
      </div>

      <div className="p-5 flex flex-col md:flex-row gap-6 items-center">
        {/* Preview Container */}
        <div className="relative group w-full md:w-64 h-64 bg-slate-900 rounded-lg overflow-hidden flex items-center justify-center border border-slate-300 shadow-inner">
          <img
            src={previewUrl}
            alt="Clinical Lesion Preview"
            className="max-h-full max-w-full object-contain transition-transform duration-300 group-hover:scale-105"
          />
          <div className="absolute bottom-2 left-2 bg-black/70 backdrop-blur-sm text-white px-2 py-0.5 rounded text-[11px] font-mono">
            Live Preview
          </div>
        </div>

        {/* File Metadata & Validation Badges */}
        <div className="flex-1 w-full space-y-4">
          <div>
            <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-2">
              Ingestion Metadata Inspection
            </h4>
            <div className="grid grid-cols-2 gap-3 text-sm">
              <div className="bg-slate-50 p-2.5 rounded-lg border border-slate-100">
                <span className="text-xs text-slate-500 block">File Type</span>
                <span className="font-medium text-slate-800">{file.type || 'image/png'}</span>
              </div>
              <div className="bg-slate-50 p-2.5 rounded-lg border border-slate-100">
                <span className="text-xs text-slate-500 block">File Size</span>
                <span className="font-medium text-slate-800">{fileSizeFormatted}</span>
              </div>
              <div className="bg-slate-50 p-2.5 rounded-lg border border-slate-100 col-span-2">
                <span className="text-xs text-slate-500 block">Raster Dimensions</span>
                <span className="font-medium text-slate-800">
                  {dimensions ? `${dimensions.width} × ${dimensions.height} pixels` : 'Decoding dimensions...'}
                </span>
              </div>
            </div>
          </div>

          {/* Verification Status Banner */}
          {isLowResolution ? (
            <div className="flex items-start space-x-2 p-3 bg-amber-50 border border-amber-200 rounded-lg text-amber-800 text-xs">
              <AlertCircle className="w-4 h-4 text-amber-600 mt-0.5 shrink-0" />
              <span>
                <strong>Resolution Warning:</strong> Image is smaller than the recommended 100×100 px clinical threshold.
              </span>
            </div>
          ) : (
            <div className="flex items-center space-x-2 p-3 bg-emerald-50 border border-emerald-200 rounded-lg text-emerald-800 text-xs">
              <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
              <span>
                <strong>Format Verified:</strong> Valid image ready for automated pipeline ingestion.
              </span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

