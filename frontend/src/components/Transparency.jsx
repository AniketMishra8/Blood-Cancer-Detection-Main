import { useEffect, useState } from 'react';
import { getMetrics } from '../api/client';

export default function Transparency() {
  const [metrics, setMetrics] = useState(null);

  useEffect(() => {
    getMetrics().then(setMetrics).catch(() => {});
  }, []);

  return (
    <section className="page-enter-active">
      <div className="page-header">
        <h1>Model Transparency</h1>
        <p>Understanding how our AI model works and its limitations</p>
      </div>

      <div className="transparency-grid">
        <div className="card">
          <h3>{'\ud83e\udde0'} Model Architecture</h3>
          <div className="architecture-diagram">
            <div className="arch-block base">VGG19<br /><small>Pre-trained on ImageNet</small></div>
            <div className="arch-arrow">{'\u2192'}</div>
            <div className="arch-block pool">Global Avg Pool</div>
            <div className="arch-arrow">{'\u2192'}</div>
            <div className="arch-block dense">Dense 256<br /><small>+ BatchNorm + Dropout</small></div>
            <div className="arch-arrow">{'\u2192'}</div>
            <div className="arch-block dense">Dense 128<br /><small>+ Dropout</small></div>
            <div className="arch-arrow">{'\u2192'}</div>
            <div className="arch-block output">Output<br /><small>Sigmoid (0-1)</small></div>
          </div>
        </div>

        <div className="card">
          <h3>{'\ud83d\udcca'} Training Metrics</h3>
          {metrics ? (
            <div className="metric-grid">
              <div className="metric-item">
                <span className="metric-value">{(metrics.validation_accuracy * 100).toFixed(2)}%</span>
                <span className="metric-label">Validation Accuracy</span>
              </div>
              <div className="metric-item">
                <span className="metric-value">{metrics.validation_loss?.toFixed(4)}</span>
                <span className="metric-label">Validation Loss</span>
              </div>
              <div className="metric-item">
                <span className="metric-value">{metrics.total_validation_samples}</span>
                <span className="metric-label">Validation Samples</span>
              </div>
              <div className="metric-item">
                <span className="metric-value">{metrics.training_date?.slice(0, 10) || 'N/A'}</span>
                <span className="metric-label">Training Date</span>
              </div>
            </div>
          ) : (
            <p className="empty-state">Model has not been trained yet. Metrics will appear after training.</p>
          )}
        </div>

        <div className="card">
          <h3>{'\ud83d\udcda'} Dataset Information</h3>
          <table className="info-table">
            <tbody>
              <tr><td><strong>Dataset</strong></td><td>C-NMC Leukemia Classification</td></tr>
              <tr><td><strong>Source</strong></td><td>SBILab, IIIT Delhi &amp; AIIMS New Delhi</td></tr>
              <tr><td><strong>Training Images</strong></td><td>~10,661 (7,272 ALL + 3,389 HEM)</td></tr>
              <tr><td><strong>Image Format</strong></td><td>BMP microscopy at 128x128</td></tr>
              <tr><td><strong>Classes</strong></td><td>ALL (Cancer) vs HEM (Normal)</td></tr>
            </tbody>
          </table>
        </div>

        <div className="card">
          <h3>{'\u26a0\ufe0f'} Limitations &amp; Transparency</h3>
          <ul className="transparency-list">
            <li>This model is for <strong>screening purposes only</strong> and must NOT replace professional medical diagnosis.</li>
            <li>The model was trained on a specific dataset and may not generalize to all types of blood cell images or equipment.</li>
            <li>Image quality, staining method, and magnification can significantly affect accuracy.</li>
            <li>Confidence scores represent model certainty, NOT medical probability of disease.</li>
            <li>Both false positives and false negatives are possible — always seek clinical validation.</li>
            <li>The base VGG19 model was pre-trained on ImageNet (general images), then fine-tuned on medical data.</li>
          </ul>
        </div>

        <div className="card">
          <h3>{'\ud83d\udd10'} Data Privacy</h3>
          <ul className="transparency-list">
            <li>All uploaded images are processed locally on this server.</li>
            <li>No data is sent to external servers or cloud services.</li>
            <li>Patient data is stored in a local SQLite database.</li>
            <li>Images can be deleted from the uploads folder at any time.</li>
          </ul>
        </div>
      </div>
    </section>
  );
}
