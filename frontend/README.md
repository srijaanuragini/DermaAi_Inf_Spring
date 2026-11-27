# DermAI Clinical Frontend

Clinical Decision Support System (CDSS) interface built with **React 18**, **Vite**, and **Tailwind CSS**.

## Structure
- `src/components/`: Modular UI units (`ImageDropzone.jsx`, `ImagePreview.jsx`, `ClinicalForm.jsx`, `Layout.jsx`, `StatusBadge.jsx`)
- `src/pages/`: Operational views (`UploadPage.jsx`, `CaseDetailPage.jsx`, `CasesListPage.jsx`)
- `src/services/`: API client (`api.js`) and token storage (`auth.js`)
- `src/App.jsx`: State view router
- `src/main.jsx`: Application entry point

## Getting Started

### 1. Install Dependencies
```bash
npm install
```

### 2. Run Development Server
Ensure the FastAPI backend is running on `http://127.0.0.1:8000`.
```bash
npm run dev
```
Open `http://localhost:5173` in your browser.

### 3. Production Build
```bash
npm run build
npm run preview
```
Production assets are generated in `dist/`.

