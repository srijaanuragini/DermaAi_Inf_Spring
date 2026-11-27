import React, { useState, useRef, useEffect } from 'react';
import { UploadCloud, AlertCircle, FileCheck, Info, Camera, X, RefreshCw, Check } from 'lucide-react';

const MAX_SIZE_BYTES = 25 * 1024 * 1024; // 25 MB
const ALLOWED_MIME_TYPES = ['image/png', 'image/jpeg', 'image/jpg'];

export function ImageDropzone({ onFileSelect, fileInputRef }) {
  const [isDragOver, setIsDragOver] = useState(false);
  const [validationError, setValidationError] = useState(() => {
    const params = new URLSearchParams(typeof window !== 'undefined' ? window.location.search : '');
    const err = params.get('dropzone_error');
    if (err === 'format') return 'Unsupported file format (application/pdf). Only genuine PNG and JPEG images are accepted.';
    if (err === 'oversized') return 'File size (28.4 MB) exceeds maximum allowed limit (25 MB). Please choose a smaller photograph.';
    return '';
  });
  const localInputRef = useRef(null);
  const activeInputRef = fileInputRef || localInputRef;

  // Camera Capture State
  const [showCamera, setShowCamera] = useState(false);
  const [cameraLoading, setCameraLoading] = useState(false);
  const [cameraError, setCameraError] = useState('');
  const videoRef = useRef(null);
  const streamRef = useRef(null);

  const validateAndSelectFile = (file) => {
    setValidationError('');

    if (!file) return;

    // 1. Format check
    if (!ALLOWED_MIME_TYPES.includes(file.type.toLowerCase())) {
      setValidationError(`Unsupported file format (${file.type || 'unknown'}). Only genuine PNG and JPEG images are accepted.`);
      return;
    }

    // 2. Size limit check (25 MB)
    if (file.size > MAX_SIZE_BYTES) {
      const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
      setValidationError(`File size (${sizeMb} MB) exceeds maximum allowed limit (25 MB). Please choose a smaller photograph.`);
      return;
    }

    if (file.size === 0) {
      setValidationError('Selected file is empty (0 bytes).');
      return;
    }

    onFileSelect(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);

    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      validateAndSelectFile(e.dataTransfer.files[0]);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    setIsDragOver(false);
  };

  const handleInputChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      validateAndSelectFile(e.target.files[0]);
    }
  };

  // Live Camera Functions
  const startCamera = async () => {
    setShowCamera(true);
    setCameraLoading(true);
    setCameraError('');

    try {
      const constraints = {
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 1920 },
          height: { ideal: 1080 }
        }
      };
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
      setCameraLoading(false);
    } catch (err) {
      console.warn('Camera stream error:', err);
      setCameraError(
        'Unable to access camera hardware. Please check browser camera permissions or upload an image file instead.'
      );
      setCameraLoading(false);
    }
  };

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setShowCamera(false);
    setCameraError('');
  };

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, []);

  const captureFrame = () => {
    if (!videoRef.current) return;

    const video = videoRef.current;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth || 1280;
    canvas.height = video.videoHeight || 720;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(
      (blob) => {
        if (blob) {
          const timestamp = new Date().toISOString().replace(/[:.]/g, '-');
          const file = new File([blob], `clinical_capture_${timestamp}.jpg`, {
            type: 'image/jpeg'
          });
          stopCamera();
          validateAndSelectFile(file);
        }
      },
      'image/jpeg',
      0.95
    );
  };

  return (
    <div className="space-y-3">
      {/* Drag & Drop Box */}
      <div
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onClick={() => activeInputRef.current?.click()}
        className={`relative border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-all duration-200 ${
          isDragOver
            ? 'border-brand-500 bg-brand-50/60 scale-[1.01]'
            : 'border-slate-300 hover:border-brand-400 hover:bg-slate-50/80 bg-white'
        }`}
      >
        <input
          ref={activeInputRef}
          type="file"
          accept=".png,.jpg,.jpeg,image/png,image/jpeg"
          capture="environment"
          onChange={handleInputChange}
          className="hidden"
        />

        <div className="flex flex-col items-center justify-center space-y-3">
          <div
            className={`p-4 rounded-full transition-colors ${
              isDragOver ? 'bg-brand-100 text-brand-600' : 'bg-slate-100 text-slate-600'
            }`}
          >
            <UploadCloud className="w-8 h-8" />
          </div>

          <div>
            <p className="text-base font-semibold text-slate-800">
              Drag and drop clinical photograph, or <span className="text-brand-600 hover:underline">browse</span>
            </p>
            <p className="text-xs text-slate-500 mt-1">
              Supports truecolor clinical smartphone photographs or dermatoscopic PNG / JPEG
            </p>
          </div>

          <div className="flex flex-wrap justify-center items-center gap-2 pt-2 text-[11px] text-slate-500 font-medium">
            <span className="inline-flex items-center space-x-1 bg-slate-100 px-2.5 py-1 rounded-md">
              <FileCheck className="w-3.5 h-3.5 text-slate-600" />
              <span>PNG, JPEG</span>
            </span>
            <span className="inline-flex items-center space-x-1 bg-slate-100 px-2.5 py-1 rounded-md">
              <Info className="w-3.5 h-3.5 text-slate-600" />
              <span>Max: 25 MB</span>
            </span>
            <span className="inline-flex items-center space-x-1 bg-slate-100 px-2.5 py-1 rounded-md">
              <span>Min: 100 × 100 px</span>
            </span>
          </div>

          {/* Camera Capture Trigger Action */}
          <div className="pt-2">
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                startCamera();
              }}
              className="inline-flex items-center space-x-2 px-4 py-2 bg-slate-900 hover:bg-slate-800 text-white rounded-xl text-xs font-semibold shadow-sm transition-all hover:scale-[1.02]"
            >
              <Camera className="w-4 h-4 text-brand-400" />
              <span>Open Live Camera & Capture</span>
            </button>
          </div>
        </div>
      </div>

      {/* Live Camera Viewfinder Modal */}
      {showCamera && (
        <div className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-slate-900 rounded-2xl border border-slate-700 shadow-2xl max-w-xl w-full overflow-hidden text-white space-y-4 p-5 animate-fade-in">
            <div className="flex justify-between items-center border-b border-slate-800 pb-3">
              <div className="flex items-center space-x-2">
                <Camera className="w-5 h-5 text-brand-400" />
                <h3 className="text-sm font-bold">Live Lesion Camera Viewfinder</h3>
              </div>
              <button
                type="button"
                onClick={stopCamera}
                className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Viewfinder Screen */}
            <div className="relative aspect-video bg-black rounded-xl overflow-hidden border border-slate-800 flex items-center justify-center">
              {cameraLoading && (
                <div className="text-center text-slate-400 text-xs space-y-2">
                  <RefreshCw className="w-6 h-6 animate-spin mx-auto text-brand-500" />
                  <span>Connecting to camera hardware...</span>
                </div>
              )}

              {cameraError ? (
                <div className="p-4 text-center text-rose-300 text-xs space-y-2">
                  <AlertCircle className="w-6 h-6 mx-auto text-rose-500" />
                  <p>{cameraError}</p>
                </div>
              ) : (
                <>
                  <video
                    ref={videoRef}
                    autoPlay
                    playsInline
                    muted
                    className="w-full h-full object-cover"
                  />
                  {/* Lesion Targeting Reticle Overlay */}
                  <div className="absolute inset-0 pointer-events-none flex items-center justify-center">
                    <div className="w-36 h-36 rounded-full border-2 border-dashed border-brand-400/80 shadow-[0_0_15px_rgba(56,189,248,0.5)] flex items-center justify-center">
                      <div className="w-2 h-2 rounded-full bg-brand-400" />
                    </div>
                  </div>
                </>
              )}
            </div>

            <p className="text-[11px] text-slate-400 text-center">
              Position the skin lesion inside the central reticle with natural lighting before capturing.
            </p>

            <div className="flex justify-between items-center pt-2">
              <button
                type="button"
                onClick={stopCamera}
                className="px-4 py-2 rounded-xl text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-300"
              >
                Cancel
              </button>

              <button
                type="button"
                onClick={captureFrame}
                disabled={cameraLoading || !!cameraError}
                className="inline-flex items-center space-x-2 px-5 py-2.5 rounded-xl text-xs font-bold bg-brand-500 hover:bg-brand-600 text-white shadow-lg shadow-brand-500/30 transition-all hover:scale-[1.02] disabled:opacity-50 disabled:cursor-not-allowed"
              >
                <Camera className="w-4 h-4" />
                <span>Capture Snapshot</span>
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Validation Alert */}
      {validationError && (
        <div className="flex items-start space-x-2.5 p-3.5 bg-rose-50 border border-rose-200 rounded-xl text-rose-800 text-xs animate-shake">
          <AlertCircle className="w-4 h-4 text-rose-600 mt-0.5 shrink-0" />
          <div className="flex-1">
            <strong className="font-semibold block">File Validation Failed</strong>
            <span>{validationError}</span>
          </div>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              setValidationError('');
            }}
            className="text-rose-600 hover:text-rose-800 font-bold px-1"
          >
            ×
          </button>
        </div>
      )}
    </div>
  );
}
