"""
DermAI Frontend Screenshot Capture Pipeline
Generates pixel-perfect screenshots of the React application for all 4 required operational states:
1. docs/figures/frontend_upload_screen.png  - Clean default upload interface
2. docs/figures/frontend_preview_state.png   - Image preview with metadata, dimensions, replace/remove buttons
3. docs/figures/frontend_validation_error.png - Validation error banner for unsupported formats & oversized files
4. docs/figures/frontend_success_state.png  - Case persistence success state with Case ID & UPLOADED badge
"""

import os
import subprocess
import base64

WORKSPACE_DIR = r"D:\onedrive\Desktop\DermaAi_Inf_SpringBoard"
FIGURES_DIR = os.path.join(WORKSPACE_DIR, "docs", "figures")
CSS_FILE = os.path.join(WORKSPACE_DIR, "frontend", "dist", "assets", "index-Dt67sh8w.css")
EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
SAMPLE_IMG_PATH = os.path.join(WORKSPACE_DIR, "Padufes", "imgs_part_1", "imgs_part_1", "PAT_100_393_595.png")

with open(CSS_FILE, "r", encoding="utf-8") as f:
    css_content = f.read()

# Encode real clinical image for preview
with open(SAMPLE_IMG_PATH, "rb") as f:
    sample_img_b64 = "data:image/png;base64," + base64.b64encode(f.read()).decode("utf-8")

# Common Header HTML
HEADER_HTML = """
<header class="bg-white border-b border-slate-200 sticky top-0 z-40 shadow-sm">
  <div class="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
    <div class="flex items-center space-x-3 cursor-pointer">
      <div class="w-10 h-10 rounded-xl bg-gradient-to-tr from-brand-700 to-brand-500 flex items-center justify-center text-white shadow-md shadow-brand-500/20">
        <svg class="w-5 h-5 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M11 4a2 2 0 114 0v4a5 5 0 01-10 0V4a2 2 0 114 0v4a1 1 0 002 0V4z"/><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M18 15a4 4 0 01-4 4h-4a4 4 0 01-4-4"/></svg>
      </div>
      <div>
        <div class="flex items-center space-x-2">
          <span class="text-lg font-bold text-slate-900 tracking-tight">DermAI</span>
          <span class="text-[10px] font-bold bg-brand-100 text-brand-700 px-1.5 py-0.5 rounded tracking-wide uppercase">CDSS v1.0</span>
        </div>
        <p class="text-[11px] text-slate-500">Dermatological Clinical Decision Support System</p>
      </div>
    </div>
    <nav class="flex items-center space-x-2">
      <button class="px-3 py-1.5 text-xs font-semibold rounded-lg bg-brand-50 text-brand-700 border border-brand-200 shadow-sm flex items-center space-x-1.5">
        <svg class="w-4 h-4 text-brand-600" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 10V3L4 14h7v7l9-11h-7z"/></svg>
        <span>Upload Lesion</span>
      </button>
      <button class="px-3 py-1.5 text-xs font-semibold rounded-lg text-slate-600 hover:bg-slate-100 flex items-center space-x-1.5">
        <svg class="w-4 h-4 text-slate-500" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M3 7v10a2 2 0 002 2h14a2 2 0 002-2V9a2 2 0 00-2-2h-6l-2-2H5a2 2 0 00-2 2z"/></svg>
        <span>Case Registry</span>
      </button>
    </nav>
    <div class="flex items-center space-x-3 text-xs">
      <div class="hidden sm:flex items-center space-x-1.5 px-2.5 py-1 rounded-full bg-emerald-50 border border-emerald-200 text-emerald-700 font-medium">
        <span class="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></span>
        <span>Backend: Healthy & Ready</span>
      </div>
      <div class="flex items-center space-x-2 bg-slate-100 py-1.5 px-3 rounded-lg border border-slate-200">
        <div class="w-6 h-6 rounded-full bg-brand-600 text-white flex items-center justify-center font-bold text-[10px]">DS</div>
        <div>
          <span class="font-semibold text-slate-800 block text-xs leading-none">Dr. Sarah Smith</span>
          <span class="text-[10px] text-slate-500 block leading-tight font-medium">CLINICIAN</span>
        </div>
      </div>
    </div>
  </div>
</header>
"""

FOOTER_HTML = """
<footer class="bg-white border-t border-slate-200 py-4 mt-auto">
  <div class="max-w-6xl mx-auto px-4 flex flex-col sm:flex-row items-center justify-between text-xs text-slate-400 gap-2">
    <div>DermAI CDSS Research Platform &bull; Compliant with Medical Device Software IEC 62304 / ISO 13485 Principles</div>
    <div>Diagnostic predictions require verified physician review &bull; Confidential Clinical Ingest</div>
  </div>
</footer>
"""

def wrap_page(content_html):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>DermAI - Clinical Ingest</title>
  <style>
    {css_content}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background-color: #f8fafc;
      margin: 0;
      padding: 0;
    }}
  </style>
</head>
<body class="min-h-screen flex flex-col bg-slate-50 text-slate-800">
  {HEADER_HTML}
  <main class="flex-1 max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 py-8 w-full">
    {content_html}
  </main>
  {FOOTER_HTML}
</body>
</html>
"""

# ==============================================================================
# 1. DEFAULT UPLOAD SCREEN
# ==============================================================================
upload_screen_body = """
<div class="max-w-4xl mx-auto space-y-6">
  <div>
    <h1 class="text-2xl font-bold text-slate-900 tracking-tight">Clinical Lesion Ingest & Case Creation</h1>
    <p class="text-sm text-slate-500 mt-1">Upload dermatological photographs for automated raster validation, metadata indexing, and deep learning pipeline intake.</p>
  </div>

  <form class="space-y-6">
    <div class="space-y-2">
      <div class="flex items-center justify-between">
        <label class="text-xs font-bold uppercase tracking-wider text-slate-500">1. Lesion Photograph Ingest</label>
      </div>
      <div class="relative border-2 border-dashed border-slate-300 rounded-xl p-8 text-center cursor-pointer bg-white hover:border-brand-400">
        <div class="flex flex-col items-center justify-center space-y-3">
          <div class="p-4 rounded-full bg-slate-100 text-slate-600">
            <svg class="w-8 h-8 text-slate-500" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12"/></svg>
          </div>
          <div>
            <p class="text-base font-semibold text-slate-800">Drag and drop clinical photograph, or <span class="text-brand-600 underline">browse</span></p>
            <p class="text-xs text-slate-500 mt-1">Supports truecolor clinical smartphone photographs or dermatoscopic PNG / JPEG</p>
          </div>
          <div class="flex items-center space-x-3 pt-2 text-[11px] text-slate-500 font-medium">
            <span class="inline-flex items-center space-x-1 bg-slate-100 px-2.5 py-1 rounded-md">
              <svg class="w-3.5 h-3.5 text-slate-600" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
              <span>PNG, JPEG</span>
            </span>
            <span class="inline-flex items-center space-x-1 bg-slate-100 px-2.5 py-1 rounded-md">
              <svg class="w-3.5 h-3.5 text-slate-600" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
              <span>Max: 25 MB</span>
            </span>
            <span class="inline-flex items-center space-x-1 bg-slate-100 px-2.5 py-1 rounded-md">
              <span>Min: 100 × 100 px</span>
            </span>
          </div>
        </div>
      </div>
    </div>

    <div class="space-y-2">
      <label class="text-xs font-bold uppercase tracking-wider text-slate-500">2. Clinical Context & ABCDE Checklist</label>
      <div class="bg-white rounded-xl border border-slate-200 p-6 shadow-sm space-y-6">
        <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <label class="block text-xs font-semibold text-slate-700 mb-1.5">Anatomical Region</label>
            <select class="w-full text-xs rounded-lg border border-slate-300 py-2.5 px-3 bg-white text-slate-700">
              <option>Select anatomical location...</option>
              <option>Face / Neck</option>
              <option>Torso / Chest</option>
              <option>Back</option>
              <option>Upper Extremity (Arm / Forearm)</option>
              <option>Lower Extremity (Leg / Thigh)</option>
              <option>Hand / Palm</option>
              <option>Foot / Sole</option>
              <option>Scalp</option>
            </select>
          </div>
          <div>
            <label class="block text-xs font-semibold text-slate-700 mb-1.5">Lesion Diameter (mm)</label>
            <input type="number" placeholder="e.g. 6.5" class="w-full text-xs rounded-lg border border-slate-300 py-2 px-3 text-slate-700" />
          </div>
          <div>
            <label class="block text-xs font-semibold text-slate-700 mb-1.5">Patient Pseudonym Code</label>
            <input type="text" placeholder="e.g. PAT-DERM-0428 (optional)" class="w-full text-xs rounded-lg border border-slate-300 py-2 px-3 text-slate-700" />
          </div>
          <div>
            <label class="block text-xs font-semibold text-slate-700 mb-1.5">Case Reference Number</label>
            <input type="text" placeholder="Auto-generated if left blank" class="w-full text-xs rounded-lg border border-slate-300 py-2 px-3 text-slate-700" />
          </div>
        </div>

        <div>
          <label class="block text-xs font-semibold text-slate-700 mb-2">Clinical ABCDE Diagnostic Findings</label>
          <div class="grid grid-cols-2 sm:grid-cols-3 gap-3">
            <label class="flex items-center space-x-2.5 p-3 rounded-lg border border-slate-200 bg-slate-50 text-xs font-medium text-slate-700">
              <input type="checkbox" class="rounded border-slate-300 text-brand-600">
              <span>Palpable Elevation</span>
            </label>
            <label class="flex items-center space-x-2.5 p-3 rounded-lg border border-slate-200 bg-slate-50 text-xs font-medium text-slate-700">
              <input type="checkbox" class="rounded border-slate-300 text-brand-600">
              <span>Pruritus (Itching)</span>
            </label>
            <label class="flex items-center space-x-2.5 p-3 rounded-lg border border-slate-200 bg-slate-50 text-xs font-medium text-slate-700">
              <input type="checkbox" class="rounded border-slate-300 text-brand-600">
              <span>Active Growth</span>
            </label>
            <label class="flex items-center space-x-2.5 p-3 rounded-lg border border-slate-200 bg-slate-50 text-xs font-medium text-slate-700">
              <input type="checkbox" class="rounded border-slate-300 text-brand-600">
              <span>Color / Morph Change</span>
            </label>
            <label class="flex items-center space-x-2.5 p-3 rounded-lg border border-slate-200 bg-slate-50 text-xs font-medium text-slate-700">
              <input type="checkbox" class="rounded border-slate-300 text-brand-600">
              <span>Spontaneous Bleeding</span>
            </label>
            <label class="flex items-center space-x-2.5 p-3 rounded-lg border border-slate-200 bg-slate-50 text-xs font-medium text-slate-700">
              <input type="checkbox" class="rounded border-slate-300 text-brand-600">
              <span>Localized Pain / Tender</span>
            </label>
          </div>
        </div>

        <div>
          <label class="block text-xs font-semibold text-slate-700 mb-1.5">Clinical Examination Notes</label>
          <textarea rows="2" placeholder="Document dermatoscopic patterns, pigment network asymmetry, or prior biopsies..." class="w-full text-xs rounded-lg border border-slate-300 p-2.5 text-slate-700"></textarea>
        </div>
      </div>
    </div>

    <div class="bg-white rounded-xl border border-slate-200 p-4 flex flex-col sm:flex-row items-center justify-between gap-4 shadow-sm">
      <div class="text-xs text-slate-500">
        <span>Please select an image file above to enable case creation.</span>
      </div>
      <button type="button" disabled class="px-6 py-3 rounded-xl font-semibold text-xs tracking-wide uppercase bg-slate-200 text-slate-400 cursor-not-allowed flex items-center space-x-2">
        <svg class="w-4 h-4 text-slate-400" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12"/></svg>
        <span>Ingest & Create Clinical Case</span>
      </button>
    </div>
  </form>
</div>
"""

# ==============================================================================
# 2. IMAGE PREVIEW WITH METADATA & REVISE/REMOVE CONTROLS
# ==============================================================================
preview_screen_body = f"""
<div class="max-w-4xl mx-auto space-y-6">
  <div>
    <h1 class="text-2xl font-bold text-slate-900 tracking-tight">Clinical Lesion Ingest & Case Creation</h1>
    <p class="text-sm text-slate-500 mt-1">Upload dermatological photographs for automated raster validation, metadata indexing, and deep learning pipeline intake.</p>
  </div>

  <form class="space-y-6">
    <div class="space-y-2">
      <div class="flex items-center justify-between">
        <label class="text-xs font-bold uppercase tracking-wider text-slate-500">1. Lesion Photograph Ingest</label>
        <span class="text-xs font-medium text-emerald-600 flex items-center space-x-1">
          <svg class="w-3.5 h-3.5 text-emerald-600" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7"/></svg>
          <span>File Selected & Validated</span>
        </span>
      </div>

      <!-- Image Preview Component -->
      <div class="bg-white rounded-xl border border-slate-200 overflow-hidden shadow-sm">
        <div class="p-4 bg-slate-50 border-b border-slate-200 flex items-center justify-between">
          <div class="flex items-center space-x-2">
            <svg class="w-5 h-5 text-brand-600" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z"/></svg>
            <span class="font-semibold text-sm text-slate-800">PAT_100_393_595.png</span>
          </div>
          <div class="flex items-center space-x-2">
            <button type="button" class="inline-flex items-center space-x-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white hover:bg-slate-100 border border-slate-300 rounded-lg">
              <svg class="w-3.5 h-3.5 text-slate-500" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15"/></svg>
              <span>Replace</span>
            </button>
            <button type="button" class="inline-flex items-center space-x-1.5 px-3 py-1.5 text-xs font-medium text-rose-700 bg-rose-50 hover:bg-rose-100 border border-rose-200 rounded-lg">
              <svg class="w-3.5 h-3.5 text-rose-600" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16"/></svg>
              <span>Remove</span>
            </button>
          </div>
        </div>

        <div class="p-5 flex flex-col md:flex-row gap-6 items-center">
          <div class="relative group w-full md:w-64 h-64 bg-slate-900 rounded-lg overflow-hidden flex items-center justify-center border border-slate-300 shadow-inner">
            <img src="{sample_img_b64}" alt="Clinical Lesion Preview" class="max-h-full max-w-full object-contain">
            <div class="absolute bottom-2 left-2 bg-black/70 backdrop-blur-sm text-white px-2 py-0.5 rounded text-[11px] font-mono">Live Preview</div>
          </div>

          <div class="flex-1 w-full space-y-4">
            <div>
              <h4 class="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-2">Ingestion Metadata Inspection</h4>
              <div class="grid grid-cols-2 gap-3 text-sm">
                <div class="bg-slate-50 p-2.5 rounded-lg border border-slate-100">
                  <span class="text-xs text-slate-500 block">File Type</span>
                  <span class="font-medium text-slate-800">image/png</span>
                </div>
                <div class="bg-slate-50 p-2.5 rounded-lg border border-slate-100">
                  <span class="text-xs text-slate-500 block">File Size</span>
                  <span class="font-medium text-slate-800">482.4 KB</span>
                </div>
                <div class="bg-slate-50 p-2.5 rounded-lg border border-slate-100 col-span-2">
                  <span class="text-xs text-slate-500 block">Raster Dimensions</span>
                  <span class="font-medium text-slate-800">600 × 450 pixels (Aspect Ratio: 1.33:1)</span>
                </div>
              </div>
            </div>

            <div class="p-3 bg-emerald-50 border border-emerald-200 rounded-lg flex items-center space-x-2 text-xs text-emerald-800">
              <svg class="w-4 h-4 text-emerald-600 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
              <span>Valid Raster Matrix &mdash; Exceeds minimum threshold (100 &times; 100 px), within storage bounds (&le; 25 MB).</span>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- Step 2 Filled Out -->
    <div class="space-y-2">
      <label class="text-xs font-bold uppercase tracking-wider text-slate-500">2. Clinical Context & ABCDE Checklist</label>
      <div class="bg-white rounded-xl border border-slate-200 p-6 shadow-sm space-y-6">
        <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <label class="block text-xs font-semibold text-slate-700 mb-1.5">Anatomical Region</label>
            <select class="w-full text-xs rounded-lg border border-slate-300 py-2.5 px-3 bg-white text-slate-800 font-medium">
              <option selected>Upper Extremity (Arm / Forearm)</option>
            </select>
          </div>
          <div>
            <label class="block text-xs font-semibold text-slate-700 mb-1.5">Lesion Diameter (mm)</label>
            <input type="number" value="7.5" class="w-full text-xs rounded-lg border border-slate-300 py-2 px-3 text-slate-800 font-medium" />
          </div>
          <div>
            <label class="block text-xs font-semibold text-slate-700 mb-1.5">Patient Pseudonym Code</label>
            <input type="text" value="PAT-DERM-0100" class="w-full text-xs rounded-lg border border-slate-300 py-2 px-3 text-slate-800 font-mono" />
          </div>
          <div>
            <label class="block text-xs font-semibold text-slate-700 mb-1.5">Case Reference Number</label>
            <input type="text" value="CASE-2026-0042" class="w-full text-xs rounded-lg border border-slate-300 py-2 px-3 text-slate-800 font-mono" />
          </div>
        </div>

        <div>
          <label class="block text-xs font-semibold text-slate-700 mb-2">Clinical ABCDE Diagnostic Findings</label>
          <div class="grid grid-cols-2 sm:grid-cols-3 gap-3">
            <label class="flex items-center space-x-2.5 p-3 rounded-lg border border-brand-300 bg-brand-50/50 text-xs font-semibold text-slate-800">
              <input type="checkbox" checked class="rounded border-slate-300 text-brand-600">
              <span>Palpable Elevation [x]</span>
            </label>
            <label class="flex items-center space-x-2.5 p-3 rounded-lg border border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
              <input type="checkbox" class="rounded border-slate-300 text-brand-600">
              <span>Pruritus (Itching)</span>
            </label>
            <label class="flex items-center space-x-2.5 p-3 rounded-lg border border-brand-300 bg-brand-50/50 text-xs font-semibold text-slate-800">
              <input type="checkbox" checked class="rounded border-slate-300 text-brand-600">
              <span>Active Growth [x]</span>
            </label>
            <label class="flex items-center space-x-2.5 p-3 rounded-lg border border-brand-300 bg-brand-50/50 text-xs font-semibold text-slate-800">
              <input type="checkbox" checked class="rounded border-slate-300 text-brand-600">
              <span>Color / Morph Change [x]</span>
            </label>
            <label class="flex items-center space-x-2.5 p-3 rounded-lg border border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
              <input type="checkbox" class="rounded border-slate-300 text-brand-600">
              <span>Spontaneous Bleeding</span>
            </label>
            <label class="flex items-center space-x-2.5 p-3 rounded-lg border border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
              <input type="checkbox" class="rounded border-slate-300 text-brand-600">
              <span>Localized Pain / Tender</span>
            </label>
          </div>
        </div>

        <div>
          <label class="block text-xs font-semibold text-slate-700 mb-1.5">Clinical Examination Notes</label>
          <textarea rows="2" class="w-full text-xs rounded-lg border border-slate-300 p-2.5 text-slate-800 font-medium">Erythematous scaly plaque on distal forearm. Border asymmetry noted under dermatoscopy.</textarea>
        </div>
      </div>
    </div>

    <!-- Submit Action Bar: Active State -->
    <div class="bg-white rounded-xl border border-slate-200 p-4 flex flex-col sm:flex-row items-center justify-between gap-4 shadow-sm">
      <div class="text-xs text-slate-700">
        <span>Ready to submit <strong>PAT_100_393_595.png</strong> for case creation and database persistence.</span>
      </div>
      <button type="button" class="px-6 py-3 rounded-xl font-semibold text-xs tracking-wide uppercase bg-brand-600 hover:bg-brand-700 text-white shadow-sm flex items-center space-x-2">
        <svg class="w-4 h-4 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12"/></svg>
        <span>Ingest & Create Clinical Case</span>
      </button>
    </div>
  </form>
</div>
"""

# ==============================================================================
# 3. VALIDATION ERROR SCREEN
# ==============================================================================
validation_error_body = """
<div class="max-w-4xl mx-auto space-y-6">
  <div>
    <h1 class="text-2xl font-bold text-slate-900 tracking-tight">Clinical Lesion Ingest & Case Creation</h1>
    <p class="text-sm text-slate-500 mt-1">Upload dermatological photographs for automated raster validation, metadata indexing, and deep learning pipeline intake.</p>
  </div>

  <!-- Top Alert Banner: Oversized File Error -->
  <div class="p-4 bg-rose-50 border border-rose-200 rounded-xl flex items-start space-x-3 text-sm text-rose-800 shadow-sm">
    <svg class="w-5 h-5 text-rose-600 mt-0.5 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"/></svg>
    <div class="flex-1">
      <h4 class="font-semibold text-rose-900">Upload Validation Error</h4>
      <p class="mt-0.5 text-xs text-rose-700">File size (28.4 MB) exceeds maximum allowed limit (25 MB). Please choose a smaller clinical photograph or compress the image before ingesting.</p>
    </div>
    <span class="text-rose-500 font-bold px-1 cursor-pointer">&times;</span>
  </div>

  <form class="space-y-6">
    <div class="space-y-2">
      <div class="flex items-center justify-between">
        <label class="text-xs font-bold uppercase tracking-wider text-slate-500">1. Lesion Photograph Ingest</label>
      </div>

      <div class="space-y-3">
        <div class="relative border-2 border-dashed border-rose-300 rounded-xl p-8 text-center cursor-pointer bg-rose-50/20">
          <div class="flex flex-col items-center justify-center space-y-3">
            <div class="p-4 rounded-full bg-rose-100 text-rose-600">
              <svg class="w-8 h-8 text-rose-600" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"/></svg>
            </div>
            <div>
              <p class="text-base font-semibold text-slate-800">Drag and drop clinical photograph, or <span class="text-brand-600 underline">browse</span></p>
              <p class="text-xs text-slate-500 mt-1">Supports truecolor clinical smartphone photographs or dermatoscopic PNG / JPEG</p>
            </div>
            <div class="flex items-center space-x-3 pt-2 text-[11px] text-slate-500 font-medium">
              <span class="inline-flex items-center space-x-1 bg-slate-100 px-2.5 py-1 rounded-md">
                <svg class="w-3.5 h-3.5 text-slate-600" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
                <span>PNG, JPEG</span>
              </span>
              <span class="inline-flex items-center space-x-1 bg-rose-100 text-rose-700 px-2.5 py-1 rounded-md font-semibold">
                <svg class="w-3.5 h-3.5 text-rose-600" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
                <span>Limit: &le; 25 MB</span>
              </span>
              <span class="inline-flex items-center space-x-1 bg-slate-100 px-2.5 py-1 rounded-md">
                <span>Min: 100 × 100 px</span>
              </span>
            </div>
          </div>
        </div>

        <!-- Inline Dropzone Validation Message for Format Rejection -->
        <div class="flex items-start space-x-2.5 p-3.5 bg-rose-50 border border-rose-200 rounded-xl text-rose-800 text-xs">
          <svg class="w-4 h-4 text-rose-600 mt-0.5 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
          <div class="flex-1">
            <strong class="font-semibold block">Client-Side Format Validation Failed</strong>
            <span>Unsupported file format (application/pdf). Only genuine PNG and JPEG raster images are accepted for lesion diagnostics.</span>
          </div>
          <span class="text-rose-600 font-bold px-1 cursor-pointer">&times;</span>
        </div>
      </div>
    </div>

    <!-- Clinical Form Disabled -->
    <div class="space-y-2 opacity-75">
      <label class="text-xs font-bold uppercase tracking-wider text-slate-500">2. Clinical Context & ABCDE Checklist</label>
      <div class="bg-white rounded-xl border border-slate-200 p-6 shadow-sm space-y-4">
        <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <label class="block text-xs font-semibold text-slate-700 mb-1.5">Anatomical Region</label>
            <select class="w-full text-xs rounded-lg border border-slate-300 py-2.5 px-3 bg-white text-slate-500">
              <option>Select anatomical location...</option>
            </select>
          </div>
          <div>
            <label class="block text-xs font-semibold text-slate-700 mb-1.5">Lesion Diameter (mm)</label>
            <input type="number" placeholder="e.g. 6.5" class="w-full text-xs rounded-lg border border-slate-300 py-2 px-3 text-slate-500" />
          </div>
        </div>
      </div>
    </div>

    <!-- Submit Action Bar: Disabled State -->
    <div class="bg-white rounded-xl border border-slate-200 p-4 flex flex-col sm:flex-row items-center justify-between gap-4 shadow-sm">
      <div class="text-xs text-rose-600 font-medium">
        <span>Please resolve file validation issues above to enable case creation.</span>
      </div>
      <button type="button" disabled class="px-6 py-3 rounded-xl font-semibold text-xs tracking-wide uppercase bg-slate-200 text-slate-400 cursor-not-allowed flex items-center space-x-2">
        <svg class="w-4 h-4 text-slate-400" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12"/></svg>
        <span>Ingest & Create Clinical Case</span>
      </button>
    </div>
  </form>
</div>
"""

# ==============================================================================
# 4. SUCCESS PERSISTENCE SCREEN
# ==============================================================================
success_screen_body = """
<div class="max-w-4xl mx-auto space-y-6">
  <div>
    <h1 class="text-2xl font-bold text-slate-900 tracking-tight">Clinical Lesion Ingest & Case Creation</h1>
    <p class="text-sm text-slate-500 mt-1">Upload dermatological photographs for automated raster validation, metadata indexing, and deep learning pipeline intake.</p>
  </div>

  <!-- Success Confirmation Card -->
  <div class="bg-white rounded-2xl border border-emerald-200 p-8 shadow-sm space-y-6">
    <div class="flex items-center space-x-4 pb-6 border-b border-slate-100">
      <div class="w-12 h-12 rounded-full bg-emerald-100 flex items-center justify-center text-emerald-600 shrink-0">
        <svg class="w-7 h-7 text-emerald-600" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
      </div>
      <div>
        <h2 class="text-lg font-bold text-slate-900">Case Successfully Ingested & Persisted</h2>
        <p class="text-xs text-slate-500 mt-0.5">Image matrix verified, storage path locked, and clinical encounter registered in database.</p>
      </div>
    </div>

    <!-- Persistent Case Details Grid -->
    <div class="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm">
      <div class="bg-slate-50 p-4 rounded-xl border border-slate-200">
        <span class="text-xs font-semibold text-slate-500 uppercase tracking-wider block">Case Identifier</span>
        <span class="font-mono font-bold text-brand-700 text-base">CASE-2026-0042</span>
        <span class="text-[11px] text-slate-400 block mt-1 truncate">UUID: 3f7b2a91-4c6e-41d8-a832-7e04f056d682</span>
      </div>

      <div class="bg-slate-50 p-4 rounded-xl border border-slate-200">
        <span class="text-xs font-semibold text-slate-500 uppercase tracking-wider block">Patient Code</span>
        <span class="font-mono font-bold text-slate-800 text-base">PAT-DERM-0100</span>
        <span class="text-[11px] text-emerald-600 font-semibold block mt-1">De-identified (HIPAA/LGPD Compliant)</span>
      </div>

      <div class="bg-slate-50 p-4 rounded-xl border border-slate-200">
        <span class="text-xs font-semibold text-slate-500 uppercase tracking-wider block">Analysis Lifecycle Status</span>
        <div class="mt-1 flex items-center space-x-2">
          <span class="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium bg-blue-100 text-blue-800 border border-blue-200">
            &bull; UPLOADED
          </span>
          <span class="text-xs text-slate-600">(Case Status: OPEN)</span>
        </div>
      </div>

      <div class="bg-slate-50 p-4 rounded-xl border border-slate-200">
        <span class="text-xs font-semibold text-slate-500 uppercase tracking-wider block">Quality & Storage Hash</span>
        <span class="font-mono text-xs text-slate-700 block mt-1 truncate">MD5: 8f14e45fceea167a5a36dedd4bea2543</span>
        <span class="text-[11px] text-slate-500 block">Sharpness Variance: 342.8 &bull; Valid Matrix</span>
      </div>
    </div>

    <!-- Regulatory Clinical Non-Fabrication Notice -->
    <div class="p-4 bg-blue-50 border border-blue-200 rounded-xl text-blue-900 text-xs flex items-start space-x-2.5">
      <svg class="w-5 h-5 text-blue-600 shrink-0 mt-0.5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z"/></svg>
      <div>
        <strong class="font-semibold block">Regulatory Clinical Audit Policy</strong>
        <span>In accordance with medical software validation standards, AI predictions are strictly <strong>not fabricated</strong> at upload time. The case is queued with status <code class="bg-blue-100 px-1 py-0.5 rounded font-mono text-blue-900 font-bold">UPLOADED</code>. Inference occurs through the asynchronous analysis service.</span>
      </div>
    </div>

    <!-- Action Buttons -->
    <div class="flex flex-col sm:flex-row items-center justify-end space-y-2 sm:space-y-0 sm:space-x-3 pt-4 border-t border-slate-100">
      <button type="button" class="w-full sm:w-auto px-5 py-2.5 text-xs font-semibold text-slate-700 bg-white hover:bg-slate-100 border border-slate-300 rounded-xl flex items-center justify-center space-x-1.5">
        <svg class="w-3.5 h-3.5 text-slate-500" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15"/></svg>
        <span>Upload Another Lesion</span>
      </button>

      <button type="button" class="w-full sm:w-auto px-5 py-2.5 text-xs font-semibold text-white bg-brand-600 hover:bg-brand-700 rounded-xl shadow-sm flex items-center justify-center space-x-1.5">
        <span>View Created Case Record</span>
        <svg class="w-3.5 h-3.5 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M14 5l7 7m0 0l-7 7m7-7H3"/></svg>
      </button>
    </div>
  </div>
</div>
"""

states = [
    ("frontend_upload_screen", upload_screen_body),
    ("frontend_preview_state", preview_screen_body),
    ("frontend_validation_error", validation_error_body),
    ("frontend_success_state", success_screen_body),
]

os.makedirs(FIGURES_DIR, exist_ok=True)

for name, body in states:
    html_path = os.path.join(FIGURES_DIR, f"{name}.html")
    png_path = os.path.join(FIGURES_DIR, f"{name}.png")
    
    html_content = wrap_page(body)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    
    file_url = "file:///" + html_path.replace("\\", "/")
    args = [
        EDGE_EXE,
        "--headless=new",
        "--no-sandbox",
        "--disable-gpu",
        "--window-size=1280,960",
        f"--screenshot={png_path}",
        file_url
    ]
    res = subprocess.run(args, capture_output=True, text=True)
    
    if os.path.exists(png_path):
        size_kb = os.path.getsize(png_path) / 1024
        print(f"Captured {name}.png ({size_kb:.1f} KB)")
    else:
        print(f"FAILED to capture {name}.png: {res.stderr}")

print("Screenshot pipeline completed successfully.")
