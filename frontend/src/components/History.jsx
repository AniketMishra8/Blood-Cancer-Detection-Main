import { useEffect, useState } from 'react';
import { getHistory } from '../api/client';

export default function History() {
  const [history, setHistory] = useState([]);

  useEffect(() => {
    getHistory().then(setHistory).catch(() => {});
  }, []);

  return (
    <section className="page-enter-active">
      <div className="page-header">
        <h1>Analysis History</h1>
        <p>View all past analyses and their results</p>
      </div>

      <div className="card">
        {history.length === 0 ? (
          <p className="empty-state">No analyses performed yet. Go to "New Analysis" to get started.</p>
        ) : (
          <div className="history-list">
            {history.map((h, i) => {
              const isNormal = h.prediction?.includes('Normal');
              const isCancer = h.prediction?.includes('Leukemia');
              const iconClass = isNormal ? 'normal' : isCancer ? 'cancer' : 'unknown';
              const icon = isNormal ? '\u2705' : isCancer ? '\u26a0\ufe0f' : '\u2753';
              const confClass = isNormal ? 'text-green' : isCancer ? 'text-red' : 'text-orange';
              const date = h.created_at ? new Date(h.created_at).toLocaleDateString() : 'N/A';
              const time = h.created_at ? new Date(h.created_at).toLocaleTimeString() : '';

              return (
                <div className="history-item" key={h.id || i}>
                  <div className={`history-icon ${iconClass}`}>{icon}</div>
                  <div className="history-info">
                    <h4>{h.prediction || 'Unknown'}</h4>
                    <p>{h.patient_name ? `Patient: ${h.patient_name} \u2022 ` : ''}{date} {time}</p>
                  </div>
                  <div className="history-result">
                    <span className={`confidence ${confClass}`}>{h.confidence ? h.confidence + '%' : 'N/A'}</span>
                    <small>Confidence</small>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
