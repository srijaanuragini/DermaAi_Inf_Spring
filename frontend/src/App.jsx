import React, { useState } from 'react';
import { Layout } from './components/Layout';
import { UploadPage } from './pages/UploadPage';
import { CaseDetailPage } from './pages/CaseDetailPage';
import { CasesListPage } from './pages/CasesListPage';
import { ClinicianDashboard } from './pages/ClinicianDashboard';
import { HistoryComparisonPage } from './pages/HistoryComparisonPage';
import { AdminDashboard } from './pages/AdminDashboard';
import { UserDashboard } from './pages/UserDashboard';

export function App() {
  const [currentView, setCurrentView] = useState('dashboard'); // 'dashboard' | 'upload' | 'cases' | 'compare' | 'admin' | 'patient' | 'detail'
  const [activeCaseId, setActiveCaseId] = useState(null);

  const handleCaseCreated = (caseId) => {
    setActiveCaseId(caseId);
    setCurrentView('detail');
  };

  const handleSelectCase = (caseId) => {
    setActiveCaseId(caseId);
    setCurrentView('detail');
  };

  const handleNavigate = (view) => {
    setCurrentView(view);
  };

  return (
    <Layout currentView={currentView} onNavigate={handleNavigate}>
      {currentView === 'dashboard' && (
        <ClinicianDashboard
          onSelectCase={handleSelectCase}
          onNewUpload={() => setCurrentView('upload')}
          onNavigateCompare={() => setCurrentView('compare')}
        />
      )}

      {currentView === 'upload' && (
        <UploadPage onCaseCreated={handleCaseCreated} />
      )}

      {currentView === 'cases' && (
        <CasesListPage
          onSelectCase={handleSelectCase}
          onNewUpload={() => setCurrentView('upload')}
        />
      )}

      {currentView === 'compare' && (
        <HistoryComparisonPage
          onSelectCase={handleSelectCase}
          onNewUpload={() => setCurrentView('upload')}
        />
      )}

      {currentView === 'admin' && (
        <AdminDashboard />
      )}

      {currentView === 'patient' && (
        <UserDashboard
          onSelectCase={handleSelectCase}
          onNewUpload={() => setCurrentView('upload')}
        />
      )}

      {currentView === 'detail' && (
        <CaseDetailPage
          caseId={activeCaseId}
          onBack={() => setCurrentView('dashboard')}
        />
      )}
    </Layout>
  );
}

export default App;
