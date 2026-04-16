import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { getPatients, getHistory, getMetrics } from '../api/client';

export default function Dashboard() {
  const navigate = useNavigate();
  const [patients, setPatients] = useState([]);
  const [history, setHistory] = useState([]);
  const [metrics, setMetrics] = useState(null);

  useEffect(() => {
    getPatients().then(setPatients).catch(() => {});
    getHistory().then(setHistory).catch(() => {});
    getMetrics().then(setMetrics).catch(() => {});
  }, []);

  const accuracy = metrics?.validation_accuracy
    ? (metrics.validation_accuracy * 100).toFixed(1) + '%'
    : 'N/A';

  return (
    <section className="page-enter-active">
      <div className="page-header">
        <h1>Dashboard</h1>
        <p>Welcome to BloodScan AI — Early Blood Cancer Detection System</p>
      </div>

      <div className="stats-grid">
        <div className="stat-card gradient-purple">
          <div className="stat-icon">{'\ud83d\udc65'}</div>
          <div className="stat-info">
            <h3>{patients.length}</h3>
            <p>Patient Profiles</p>
          </div>
        </div>
        <div className="stat-card gradient-blue">
          <div className="stat-icon">{'\ud83d\udd2c'}</div>
          <div className="stat-info">
            <h3>{history.length}</h3>
            <p>Total Analyses</p>
          </div>
        </div>
        <div className="stat-card gradient-green">
          <div className="stat-icon">{'\ud83c\udfaf'}</div>
          <div className="stat-info">
            <h3>{accuracy}</h3>
            <p>Model Accuracy</p>
          </div>
        </div>
        <div className="stat-card gradient-orange">
          <div className="stat-icon">{'\ud83e\uddec'}</div>
          <div className="stat-info">
            <h3>VGG19</h3>
            <p>Architecture</p>
          </div>
        </div>
      </div>

      <div className="dashboard-grid">
        <div className="card quick-actions">
          <h3>Quick Actions</h3>
          <div className="actions-grid">
            <button className="action-btn" onClick={() => navigate('/analysis')}>
              <span className="action-icon">{'\ud83d\udd2c'}</span>
              <span>New Analysis</span>
            </button>
            <button className="action-btn" onClick={() => navigate('/patients')}>
              <span className="action-icon">{'\u2795'}</span>
              <span>Add Patient</span>
            </button>
            <button className="action-btn" onClick={() => navigate('/history')}>
              <span className="action-icon">{'\ud83d\udccb'}</span>
              <span>View History</span>
            </button>
            <button className="action-btn" onClick={() => navigate('/transparency')}>
              <span className="action-icon">{'\ud83d\udd0d'}</span>
              <span>Model Info</span>
            </button>
          </div>
        </div>

        <div className="card info-card">
          <h3>About Leukemia Detection</h3>
          <p>Acute Lymphoblastic Leukemia (ALL) is the most common type of childhood cancer. Early detection significantly improves treatment outcomes.</p>
          <p>Our AI model analyzes blood cell microscopy images to distinguish between normal cells (HEM) and cancerous cells (ALL) with high accuracy using deep learning.</p>
          <div className="disclaimer-banner">
            {'\u26a0\ufe0f'} <strong>Medical Disclaimer:</strong> This tool is for screening purposes only. Always consult a qualified healthcare provider.
          </div>
        </div>
      </div>
    </section>
  );
}
