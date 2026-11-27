import React, { useState, useEffect } from 'react';
import {
  ArrowLeft,
  Clock,
  FileImage,
  ShieldCheck,
  User,
  Calendar,
  AlertCircle,
  RefreshCw,
  Cpu,
  CheckCircle2,
  AlertTriangle,
  Sparkles,
  BarChart3,
  Layers,
  Send,
  Sliders,
  ChevronRight,
  Focus,
  Download
} from 'lucide-react';
import { api } from '../services/api';
import { StatusBadge } from '../components/StatusBadge';

export function CaseDetailPage({ caseId, onBack }) {
  const [caseData, setCaseData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  // Preprocessing state
  const [preprocessingLoading, setPreprocessingLoading] = useState({});
  const [preprocessingResults, setPreprocessingResults] = useState({});

  // Deep Learning Inference state
  const [analyzing, setAnalyzing] = useState(false);
  const [analysisResult, setAnalysisResult] = useState(null);
  const [showHeatmap, setShowHeatmap] = useState(true);

  // Clinical Review state
  const [reviewForm, setReviewForm] = useState({
    agreed_with_ai: true,
    final_clinical_diagnosis: 'NEV',
    biopsy_ordered: false,
    biopsy_pathology_result: '',
    clinician_comments: ''
  });
  const [submittingReview, setSubmittingReview] = useState(false);
  const [reviewSuccess, setReviewSuccess] = useState(false);

  // Case History
  const [caseHistory, setCaseHistory] = useState(null);
  const [downloadingReport, setDownloadingReport] = useState(false);

  const handleDownloadPdfReport = async () => {
    setDownloadingReport(true);
    try {
      await api.downloadCaseReport(caseId);
    } catch (err) {
      alert(`Report download error: ${err.message}`);
    } finally {
      setDownloadingReport(false);
    }
  };

  const fetchCaseDetails = () => {
    if (!caseId) return;
    setLoading(true);
    setError('');

    api.getCase(caseId)
      .then(data => {
        setCaseData(data);
        setLoading(false);
        // Also fetch history
        api.getCaseHistory(caseId).then(h => setCaseHistory(h)).catch(() => {});
      })
      .catch(err => {
        setError(err.message || 'Failed to fetch case details.');
        setLoading(false);
      });
  };

  useEffect(() => {
    fetchCaseDetails();
  }, [caseId]);

  const handleRunPreprocessing = async (imageId) => {
    setPreprocessingLoading(prev => ({ ...prev, [imageId]: true }));
    try {
      const res = await api.preprocessImage(caseId, imageId);
      setPreprocessingResults(prev => ({ ...prev, [imageId]: res }));
    } catch (err) {
      alert(`Preprocessing error: ${err.message}`);
    } finally {
      setPreprocessingLoading(prev => ({ ...prev, [imageId]: false }));
    }
  };

  const handleRunAIAnalysis = async () => {
    setAnalyzing(true);
    try {
      const res = await api.analyzeCase(caseId);
      setAnalysisResult(res);
      // Pre-fill review form with AI prediction
      if (res.predicted_class) {
        setReviewForm(prev => ({
          ...prev,
          final_clinical_diagnosis: res.predicted_class
        }));
      }
      // Refresh case record to reflect ANALYZED status
      fetchCaseDetails();
    } catch (err) {
      alert(`AI Inference Error: ${err.message}`);
    } finally {
      setAnalyzing(false);
    }
  };

  const handleSubmitReview = async (e) => {
    e.preventDefault();
    setSubmittingReview(true);
    try {
      await api.submitClinicalReview(caseId, reviewForm);
      setReviewSuccess(true);
      fetchCaseDetails();
      setTimeout(() => setReviewSuccess(false), 4000);
    } catch (err) {
      alert(`Review submission failed: ${err.message}`);
    } finally {
      setSubmittingReview(false);
    }
  };

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center p-16 space-y-3">
        <RefreshCw className="w-8 h-8 text-brand-600 animate-spin" />
        <p className="text-sm text-slate-500 font-medium">Fetching case record from backend...</p>
      </div>
    );
  }

  if (error || !caseData) {
    return (
      <div className="max-w-2xl mx-auto p-6 bg-rose-50 border border-rose-200 rounded-xl space-y-4">
        <div className="flex items-center space-x-2 text-rose-800 font-semibold">
          <AlertCircle className="w-5 h-5 text-rose-600" />
          <span>Case Retrieval Failure</span>
        </div>
        <p className="text-sm text-rose-700">{error || 'Case not found'}</p>
        <button
          onClick={onBack}
          className="inline-flex items-center space-x-1.5 px-4 py-2 bg-white border border-rose-300 rounded-lg text-xs font-semibold text-rose-800 hover:bg-rose-100"
        >
          <ArrowLeft className="w-4 h-4" />
          <span>Back to Ingest</span>
        </button>
      </div>
    );
  }

  const primaryImage = caseData.images && caseData.images.length > 0 ? caseData.images[0] : null;

  return (
    <div className="max-w-5xl mx-auto space-y-6">
      {/* Top Bar with Back Button and Lifecycle Status */}
      <div className="flex items-center justify-between">
        <button
          onClick={onBack}
          className="inline-flex items-center space-x-1.5 text-xs font-semibold text-slate-600 hover:text-slate-900 bg-white hover:bg-slate-100 px-3.5 py-2 rounded-lg border border-slate-200 transition-colors"
        >
          <ArrowLeft className="w-4 h-4" />
          <span>Back to Previous View</span>
        </button>

        <div className="flex items-center space-x-3">
          <button
            type="button"
            onClick={handleDownloadPdfReport}
            disabled={downloadingReport}
            className="inline-flex items-center space-x-1.5 text-xs font-semibold text-slate-700 hover:text-slate-900 bg-white hover:bg-slate-50 px-3.5 py-2 rounded-lg border border-slate-300 shadow-sm transition-all"
            title="Generate and download full automated clinical analysis PDF report"
          >
            <Download className={`w-3.5 h-3.5 ${downloadingReport ? 'animate-bounce text-brand-600' : 'text-slate-600'}`} />
            <span>{downloadingReport ? 'Building PDF...' : 'Download Analysis Report (PDF)'}</span>
          </button>

          <span className="text-xs text-slate-400">Current Lifecycle:</span>
          <StatusBadge status={caseData.current_status} />
        </div>
      </div>

      {/* Case Overview Card */}
      <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm space-y-6">
        <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4 pb-4 border-b border-slate-100">
          <div>
            <span className="text-xs font-bold uppercase tracking-wider text-brand-600 block">
              DermAI Clinical Case Encounter
            </span>
            <h1 className="text-2xl font-bold font-mono text-slate-900 mt-0.5">
              {caseData.case_number}
            </h1>
          </div>

          <div className="text-left sm:text-right text-xs text-slate-500">
            <span className="block font-mono text-[11px] text-slate-400">UUID: {caseData.case_id}</span>
            <span className="flex items-center sm:justify-end space-x-1 mt-1 text-slate-600">
              <Calendar className="w-3.5 h-3.5" />
              <span>Created: {new Date(caseData.created_at).toLocaleString()}</span>
            </span>
          </div>
        </div>

        {/* Clinical Attribution Metadata Grid */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs">
          <div className="bg-slate-50 p-3.5 rounded-xl border border-slate-200">
            <span className="text-slate-400 block mb-1">Patient Pseudo-ID</span>
            <span className="font-mono font-bold text-slate-800 text-sm">{caseData.patient_pseudo_id}</span>
          </div>

          <div className="bg-slate-50 p-3.5 rounded-xl border border-slate-200">
            <span className="text-slate-400 block mb-1">Attending Clinician</span>
            <span className="font-semibold text-slate-800 text-sm flex items-center space-x-1">
              <User className="w-3.5 h-3.5 text-slate-500" />
              <span>{caseData.clinician_username}</span>
            </span>
          </div>

          <div className="bg-slate-50 p-3.5 rounded-xl border border-slate-200">
            <span className="text-slate-400 block mb-1">Attached Lesion Photographs</span>
            <span className="font-bold text-slate-800 text-sm">{caseData.images?.length || 0} image(s)</span>
          </div>
        </div>

        {caseData.clinical_notes && (
          <div className="bg-slate-50 p-4 rounded-xl border border-slate-200 text-xs">
            <h4 className="font-semibold text-slate-600 mb-1">Clinical Observations:</h4>
            <p className="text-slate-700 leading-relaxed">{caseData.clinical_notes}</p>
          </div>
        )}

        {/* AI Inference Trigger Banner */}
        <div className="bg-gradient-to-r from-brand-900 via-brand-800 to-indigo-950 p-5 rounded-2xl text-white shadow-md flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center space-x-2">
              <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-white/20 text-white uppercase tracking-wider">
                Model Inference
              </span>
              <span className="text-xs text-brand-200 font-mono">MobileNetV3 / Ensemble</span>
            </div>
            <h3 className="text-base font-bold">Deep Learning Diagnostic Decision Support</h3>
            <p className="text-xs text-brand-200 max-w-xl">
              Execute standardized preprocessing, calibrated softmax probability estimation, and weakly supervised lesion localization.
            </p>
          </div>

          <button
            type="button"
            onClick={handleRunAIAnalysis}
            disabled={analyzing || !primaryImage}
            className="inline-flex items-center space-x-2 px-5 py-2.5 rounded-xl text-xs font-bold bg-white text-brand-950 hover:bg-brand-50 shadow-lg shadow-black/20 transition-all hover:scale-[1.02] disabled:opacity-50 disabled:cursor-not-allowed whitespace-nowrap"
          >
            {analyzing ? (
              <>
                <RefreshCw className="w-4 h-4 animate-spin text-brand-700" />
                <span>Running Inference...</span>
              </>
            ) : (
              <>
                <Sparkles className="w-4 h-4 text-brand-600" />
                <span>Execute AI Diagnosis</span>
              </>
            )}
          </button>
        </div>

        {/* AI Analysis Results Display */}
        {analysisResult && (
          <div className="p-6 bg-slate-50 rounded-2xl border-2 border-brand-500 shadow-md space-y-6 animate-fade-in">
            <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-3 border-b border-slate-200 pb-4">
              <div>
                <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-brand-100 text-brand-800 uppercase tracking-wider">
                  Neural Diagnosis Result
                </span>
                <h3 className="text-xl font-bold text-slate-900 mt-1">
                  Primary Classification: <span className="text-brand-700">{analysisResult.predicted_class}</span> ({analysisResult.predicted_class_name})
                </h3>
              </div>

              {/* Malignancy Risk Badge */}
              <div className="flex items-center space-x-2">
                <span className="text-xs text-slate-400">Malignancy Risk:</span>
                <span className={`px-3 py-1 rounded-xl text-xs font-bold uppercase tracking-wider flex items-center space-x-1.5 shadow-sm ${
                  analysisResult.malignancy_risk === 'CRITICAL'
                    ? 'bg-rose-100 text-rose-800 border border-rose-300'
                    : analysisResult.malignancy_risk === 'HIGH'
                    ? 'bg-orange-100 text-orange-800 border border-orange-300'
                    : analysisResult.malignancy_risk === 'MODERATE'
                    ? 'bg-amber-100 text-amber-800 border border-amber-300'
                    : 'bg-emerald-100 text-emerald-800 border border-emerald-300'
                }`}>
                  <AlertTriangle className="w-4 h-4" />
                  <span>{analysisResult.malignancy_risk} RISK</span>
                </span>
              </div>
            </div>

            {/* Confidence Metrics Comparison */}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs">
              <div className="bg-white p-3.5 rounded-xl border border-slate-200">
                <span className="text-slate-400 block mb-0.5">Raw Softmax Confidence</span>
                <span className="text-xl font-bold font-mono text-slate-900">
                  {analysisResult.confidence_percentage}
                </span>
                <span className="text-[10px] text-slate-400 block mt-0.5">Uncalibrated Output</span>
              </div>

              <div className="bg-white p-3.5 rounded-xl border border-brand-200 bg-brand-50/20">
                <span className="text-brand-700 font-semibold block mb-0.5">Temperature-Calibrated</span>
                <span className="text-xl font-bold font-mono text-brand-700">
                  {analysisResult.calibrated_confidence_percentage || analysisResult.confidence_percentage}
                </span>
                <span className="text-[10px] text-brand-600 block mt-0.5">
                  T* = {analysisResult.temperature} (NLL Optimized)
                </span>
              </div>

              <div className="bg-white p-3.5 rounded-xl border border-slate-200">
                <span className="text-slate-400 block mb-0.5">Model Architecture</span>
                <span className="text-sm font-bold font-mono text-slate-800 block truncate">
                  {analysisResult.model_version}
                </span>
                <span className="text-[10px] text-slate-400 block mt-0.5">ImageNet Pretrained</span>
              </div>
            </div>

            {/* Top-3 / Top-5 Differential Diagnoses Bars */}
            <div className="bg-white p-5 rounded-xl border border-slate-200 space-y-3">
              <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-2">
                <BarChart3 className="w-4 h-4 text-brand-600" />
                <span>Ranked Differential Diagnosis Probabilities</span>
              </h4>

              <div className="space-y-2.5">
                {(analysisResult.top_predictions || []).map((item) => (
                  <div key={item.rank} className="space-y-1">
                    <div className="flex justify-between items-center text-xs">
                      <span className="font-semibold text-slate-800 flex items-center space-x-2">
                        <span className="w-5 h-5 rounded-full bg-slate-100 text-slate-600 flex items-center justify-center text-[10px] font-bold">
                          {item.rank}
                        </span>
                        <span>{item.class_name} ({item.class_code})</span>
                      </span>
                      <span className="font-mono font-bold text-slate-700">{item.percentage}</span>
                    </div>
                    <div className="w-full bg-slate-100 rounded-full h-2.5 overflow-hidden">
                      <div
                        className={`h-2.5 rounded-full transition-all duration-500 ${
                          item.rank === 1 ? 'bg-brand-600' : (item.rank === 2 ? 'bg-indigo-400' : 'bg-slate-300')
                        }`}
                        style={{ width: `${Math.max(item.probability * 100, 3)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Weakly Supervised Localization ROI Details */}
            {analysisResult.localization && (
              <div className="bg-white p-4 rounded-xl border border-slate-200 text-xs space-y-2">
                <div className="flex justify-between items-center">
                  <span className="font-bold text-slate-800 flex items-center space-x-1.5">
                    <Focus className="w-4 h-4 text-brand-600" />
                    <span>Lesion Localization ROI (Weakly Supervised Grad-CAM)</span>
                  </span>
                  <span className="text-[11px] font-mono text-slate-500">
                    Energy inside box: <strong>{((analysisResult.localization.energy_inside_box || 0) * 100).toFixed(1)}%</strong>
                  </span>
                </div>
                {analysisResult.localization.bbox && (
                  <p className="text-[11px] font-mono text-slate-600">
                    Bounding Box Coordinates: [ymin: {analysisResult.localization.bbox[0]}, xmin: {analysisResult.localization.bbox[1]}, ymax: {analysisResult.localization.bbox[2]}, xmax: {analysisResult.localization.bbox[3]}]
                  </p>
                )}
              </div>
            )}
          </div>
        )}

        {/* Attached Photographs & Quality Details */}
        <div className="space-y-4">
          <h3 className="text-sm font-bold text-slate-900 flex items-center space-x-2">
            <FileImage className="w-4 h-4 text-brand-600" />
            <span>Attached Dermatological Photograph & Preprocessing</span>
          </h3>

          {caseData.images && caseData.images.length > 0 ? (
            caseData.images.map(img => {
              const prepResult = preprocessingResults[img.image_id];
              const isPrepLoading = preprocessingLoading[img.image_id];

              return (
                <div key={img.image_id} className="p-4 rounded-xl border border-slate-200 bg-slate-50/50 space-y-3">
                  <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-3">
                    <div className="space-y-0.5">
                      <div className="flex items-center space-x-2">
                        <span className="font-semibold text-xs text-slate-900">{img.original_filename}</span>
                        <StatusBadge status={img.analysis_status} />
                      </div>
                      <p className="text-[11px] text-slate-500">
                        Resolution: <strong>{img.width_pixels}×{img.height_pixels} px</strong> | Sharpness: <strong>{img.laplacian_blur_score}</strong>
                      </p>
                    </div>

                    <button
                      type="button"
                      onClick={() => handleRunPreprocessing(img.image_id)}
                      disabled={isPrepLoading}
                      className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-brand-600 hover:bg-brand-700 text-white shadow-sm transition-colors disabled:bg-slate-300"
                    >
                      {isPrepLoading ? 'Running 8 Steps...' : (prepResult ? 'Re-run Preprocessing' : 'Run 8-Stage Preprocessing')}
                    </button>
                  </div>
                </div>
              );
            })
          ) : (
            <p className="text-xs text-slate-400 italic">No photographs attached.</p>
          )}
        </div>

        {/* Clinical Pathologist Review Submission Form */}
        <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm space-y-4">
          <div className="flex items-center space-x-2 border-b border-slate-100 pb-3">
            <ShieldCheck className="w-5 h-5 text-emerald-600" />
            <h3 className="text-sm font-bold text-slate-900">
              Clinical Pathologist / Clinician Case Review & Diagnostic Sign-Off
            </h3>
          </div>

          {reviewSuccess && (
            <div className="p-3 bg-emerald-50 border border-emerald-200 text-emerald-800 text-xs rounded-xl flex items-center space-x-2 font-medium">
              <CheckCircle2 className="w-4 h-4 text-emerald-600" />
              <span>Clinical review successfully recorded! Case status updated to REVIEWED.</span>
            </div>
          )}

          <form onSubmit={handleSubmitReview} className="space-y-4 text-xs">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label className="font-semibold text-slate-700 block mb-1">Do you agree with the AI Diagnosis?</label>
                <div className="flex items-center space-x-4 mt-1.5">
                  <label className="flex items-center space-x-1.5 cursor-pointer">
                    <input
                      type="radio"
                      name="agree"
                      checked={reviewForm.agreed_with_ai === true}
                      onChange={() => setReviewForm(prev => ({ ...prev, agreed_with_ai: true }))}
                      className="text-brand-600 focus:ring-brand-500"
                    />
                    <span>Concur with AI</span>
                  </label>
                  <label className="flex items-center space-x-1.5 cursor-pointer">
                    <input
                      type="radio"
                      name="agree"
                      checked={reviewForm.agreed_with_ai === false}
                      onChange={() => setReviewForm(prev => ({ ...prev, agreed_with_ai: false }))}
                      className="text-brand-600 focus:ring-brand-500"
                    />
                    <span>Override Diagnosis</span>
                  </label>
                </div>
              </div>

              <div>
                <label className="font-semibold text-slate-700 block mb-1">Final Confirmed Clinical Diagnosis</label>
                <select
                  value={reviewForm.final_clinical_diagnosis}
                  onChange={(e) => setReviewForm(prev => ({ ...prev, final_clinical_diagnosis: e.target.value }))}
                  className="w-full border border-slate-300 rounded-lg px-3 py-1.5 bg-white text-slate-800 focus:ring-2 focus:ring-brand-500"
                >
                  <option value="ACK">ACK - Actinic Keratosis</option>
                  <option value="BCC">BCC - Basal Cell Carcinoma</option>
                  <option value="MEL">MEL - Melanoma</option>
                  <option value="NEV">NEV - Melanocytic Nevus</option>
                  <option value="SCC">SCC - Squamous Cell Carcinoma</option>
                  <option value="SEK">SEK - Seborrheic Keratosis</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 items-center">
              <label className="flex items-center space-x-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={reviewForm.biopsy_ordered}
                  onChange={(e) => setReviewForm(prev => ({ ...prev, biopsy_ordered: e.target.checked }))}
                  className="rounded text-brand-600 focus:ring-brand-500"
                />
                <span className="font-semibold text-slate-700">Histopathological Biopsy Ordered</span>
              </label>

              {reviewForm.biopsy_ordered && (
                <input
                  type="text"
                  placeholder="Biopsy Pathology Specimen ID or Result..."
                  value={reviewForm.biopsy_pathology_result}
                  onChange={(e) => setReviewForm(prev => ({ ...prev, biopsy_pathology_result: e.target.value }))}
                  className="border border-slate-300 rounded-lg px-3 py-1.5 text-xs text-slate-800 focus:ring-2 focus:ring-brand-500"
                />
              )}
            </div>

            <div>
              <label className="font-semibold text-slate-700 block mb-1">Clinician / Pathologist Diagnostic Comments</label>
              <textarea
                rows="2"
                placeholder="Enter clinical examination notes or pathological differential rationale..."
                value={reviewForm.clinician_comments}
                onChange={(e) => setReviewForm(prev => ({ ...prev, clinician_comments: e.target.value }))}
                className="w-full border border-slate-300 rounded-lg p-2.5 text-xs text-slate-800 focus:ring-2 focus:ring-brand-500"
              />
            </div>

            <div className="flex justify-end">
              <button
                type="submit"
                disabled={submittingReview}
                className="inline-flex items-center space-x-1.5 px-4 py-2 bg-emerald-600 hover:bg-emerald-700 text-white rounded-lg font-semibold text-xs shadow-sm transition-colors"
              >
                <Send className="w-3.5 h-3.5" />
                <span>{submittingReview ? 'Signing...' : 'Sign & Submit Clinical Review'}</span>
              </button>
            </div>
          </form>
        </div>
      </div>
    </div>
  );
}
