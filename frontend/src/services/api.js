// DermAI API Client — Matches documented backend contract in docs/api_contract.md
import { authService } from './auth';

const BASE_URL = ''; // Relative path leverages Vite dev server proxy to http://127.0.0.1:8000

class ApiError extends Error {
  constructor(message, status, data) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.data = data;
  }
}

async function request(endpoint, options = {}) {
  const url = `${BASE_URL}${endpoint}`;
  const headers = options.headers || {};

  const token = authService.getToken();
  if (token && !headers['Authorization']) {
    headers['Authorization'] = `Bearer ${token}`;
  }

  const config = {
    ...options,
    headers
  };

  let response;
  try {
    response = await fetch(url, config);
  } catch (err) {
    throw new ApiError('Network connection failure. Backend service may be unreachable.', 0, null);
  }

  let data = null;
  const contentType = response.headers.get('content-type');
  if (contentType && contentType.includes('application/json')) {
    try {
      data = await response.json();
    } catch {
      data = null;
    }
  }

  if (!response.ok) {
    const errorDetail = data?.detail || `HTTP ${response.status}: ${response.statusText}`;
    throw new ApiError(errorDetail, response.status, data);
  }

  return data;
}

export const api = {
  // 1. Health Diagnostics
  async getHealth() {
    return request('/health');
  },

  async getReadiness() {
    return request('/ready');
  },

  // 2. Authentication
  async login(username, password) {
    const data = await request('/api/v1/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password })
    });
    if (data?.access_token) {
      authService.setToken(data.access_token);
      authService.setUser({
        userId: data.user_id,
        username: data.username,
        role: data.role,
        fullName: data.full_name
      });
    }
    return data;
  },

  async register(userData) {
    return request('/api/v1/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(userData)
    });
  },

  async getCurrentUser() {
    return request('/api/v1/auth/me');
  },

  // 3. Direct Upload-to-Case Workflow (Task 1)
  async uploadCaseWithImage(formData) {
    // Note: Do not set Content-Type header manually for FormData; browser sets boundary
    return request('/api/v1/cases/upload', {
      method: 'POST',
      body: formData
    });
  },

  // 4. Case Management & Retrieval
  async getCase(caseId) {
    return request(`/api/v1/cases/${caseId}`);
  },

  async listCases(page = 1, pageSize = 20, status = null) {
    let url = `/api/v1/cases?page=${page}&page_size=${pageSize}`;
    if (status) {
      url += `&status=${encodeURIComponent(status)}`;
    }
    return request(url);
  },

  // 5. Clinical Preprocessing Pipeline (Task 3)
  async preprocessImage(caseId, imageId) {
    return request(`/api/v1/cases/${caseId}/images/${imageId}/preprocess`, {
      method: 'POST'
    });
  },

  async getPreprocessingMetadata(caseId, imageId) {
    return request(`/api/v1/cases/${caseId}/images/${imageId}/preprocess`);
  },

  // 6. Deep Learning Inference & Analysis (Task 5 & Advanced AI)
  async analyzeCase(caseId) {
    return request(`/api/v1/cases/${caseId}/analyze`, {
      method: 'POST'
    });
  },

  // 7. Clinical Dashboard & History
  async getStatsSummary() {
    return request('/api/v1/cases/stats/summary');
  },

  async getCaseHistory(caseId) {
    return request(`/api/v1/cases/${caseId}/history`);
  },

  async submitClinicalReview(caseId, reviewData) {
    return request(`/api/v1/cases/${caseId}/review`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(reviewData)
    });
  },

  // 8. System Administration
  async getAdminOverview() {
    return request('/api/v1/cases/admin/overview');
  },

  // 9. Automated Clinical Analysis Report Export (Task 14)
  async downloadCaseReport(caseId) {
    const token = authService.getToken();
    const headers = token ? { 'Authorization': `Bearer ${token}` } : {};
    const res = await fetch(`/api/v1/cases/${caseId}/report/pdf`, { headers });
    if (!res.ok) {
      throw new Error(`Report generation failed: HTTP ${res.status}`);
    }
    const blob = await res.blob();
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `DermAI_Report_${caseId.substring(0, 8)}.pdf`;
    document.body.appendChild(a);
    a.click();
    window.URL.revokeObjectURL(url);
    document.body.removeChild(a);
    return true;
  }
};

