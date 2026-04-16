import { useEffect, useRef, useState } from 'react';
import toast from 'react-hot-toast';
import { predictImage, getPatients } from '../api/client';

export default function Analysis() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [patients, setPatients] = useState([]);
  const [patientId, setPatientId] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [dragover, setDragover] = useState(false);
  const fileInputRef = useRef(null);

  useEffect(() => {
    getPatients().then(setPatients).catch(() => {});
  }, []);

  function handleFile(file) {
    const valid = /\.(bmp|jpg|jpeg|png|tif|tiff)$/i;
    if (!valid.test(file.name)) {
      toast.error('Please upload a valid image file (BMP, JPG, PNG, TIFF)');
      return;
    }
    setSelectedFile(file);
    setResult(null);
    const reader = new FileReader();
    reader.onload = (e) => setPreview(e.target.result);
    reader.readAsDataURL(file);
  }

  async function handleAnalyze() {
    if (!selectedFile) return;
    setLoading(true);
    setResult(null);
    try {
      const res = await predictImage(selectedFile, patientId || null);
      setResult(res);
      toast.success('Analysis complete!');
    } catch (err) {
      toast.error(err.message || 'Analysis failed');
    } finally {
      setLoading(false);
    }
  }

  const isNormal = result?.class_label === 'HEM';
  const isDemo = result?.demo_mode;

  return (
    <section className="page-enter-active">
      <div className="page-header">
        <h1>New Analysis</h1>
        <p>Upload a blood cell microscopy image for AI-powered cancer detection</p>
      </div>

      <div className="analysis-container">
        <div className="card">
          {/* Patient Selection */}
          <div className="form-group">
            <label>Select Patient (Optional)</label>
            <select className="form-control" value={patientId} onChange={e => setPatientId(e.target.value)}>
              <option value="">— Anonymous Analysis —</option>
              {patients.map(p => (
                <option key={p.id} value={p.id}>
                  {p.name}{p.age ? ` (Age: ${p.age})` : ''}
                </option>
              ))}
            </select>
          </div>

          {/* Upload Area */}
          <div
            className={`upload-zone ${dragover ? 'dragover' : ''} ${preview ? 'has-image' : ''}`}
            onClick={() => fileInputRef.current?.click()}
            onDragOver={e => { e.preventDefault(); setDragover(true); }}
            onDragLeave={() => setDragover(false)}
            onDrop={e => { e.preventDefault(); setDragover(false); if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]); }}
          >
            {preview ? (
              <img src={preview} className="image-preview" alt="Preview" />
            ) : (
              <div className="upload-placeholder">
                <span className="upload-icon-large">{'\ud83d\udce4'}</span>
                <h3>Drop Blood Cell Image Here</h3>
                <p>or click to browse files</p>
                <span className="upload-formats">Supported: BMP, JPG, PNG, TIFF</span>
              </div>
            )}
            <input
              ref={fileInputRef}
              type="file"
              accept=".bmp,.jpg,.jpeg,.png,.tif,.tiff"
              hidden
              onChange={e => { if (e.target.files[0]) handleFile(e.target.files[0]); }}
            />
          </div>

          <button className="btn btn-primary btn-full" disabled={!selectedFile || loading} onClick={handleAnalyze}>
            <span className="btn-icon">{'\ud83d\ude80'}</span> {loading ? 'Analyzing...' : 'Analyze Image'}
          </button>
        </div>

        {/* Results Panel */}
        {(loading || result) && (
          <div className="card results-panel">
            {loading && (
              <div className="loading-overlay">
                <div className="loader"></div>
                <p>AI is analyzing the blood cell image...</p>
              </div>
            )}

            {result && !loading && (
              <div>
                <h3>{'\ud83d\udcca'} Analysis Results</h3>
                <div className="result-main">
                  <div className={`result-badge ${isDemo ? 'unknown' : (isNormal ? 'normal' : 'cancer')}`}>
                    {isDemo ? 'DEMO MODE' : (isNormal ? 'NORMAL' : 'ALERT')}
                  </div>
                  <h2 style={{ color: isDemo ? 'var(--text-secondary)' : (isNormal ? 'var(--accent-green)' : 'var(--accent-red)') }}>
                    {result.prediction}
                  </h2>
                  <p>
                    {isDemo ? (result.message || 'Model not available.')
                      : isNormal ? 'The blood cell appears to be normal/healthy (Hematogone).'
                      : 'The blood cell shows characteristics of Acute Lymphoblastic Leukemia (ALL). Please consult a medical professional.'}
                  </p>
                </div>

                <div className="result-details">
                  <div className="result-row">
                    <span className="result-key">Classification</span>
                    <span className="result-value">{result.class_label || 'N/A'}</span>
                  </div>
                  <div className="result-row">
                    <span className="result-key">Confidence</span>
                    <span className="result-value">{result.confidence ? result.confidence + '%' : 'N/A'}</span>
                  </div>
                  <div className="result-row">
                    <span className="result-key">Risk Level</span>
                    <span className={`result-value ${result.risk_level === 'low' ? 'text-green' : result.risk_level === 'high' ? 'text-red' : 'text-orange'}`}>
                      {result.risk_level ? result.risk_level.charAt(0).toUpperCase() + result.risk_level.slice(1) : 'Unknown'}
                    </span>
                  </div>
                </div>

                {result.probabilities && (
                  <div className="probability-bars">
                    <h4>Class Probabilities</h4>
                    <div className="prob-item">
                      <div className="prob-label">
                        <span>HEM (Normal)</span>
                        <span>{result.probabilities['HEM (Normal)'] || 0}%</span>
                      </div>
                      <div className="prob-bar">
                        <div className="prob-fill green" style={{ width: `${result.probabilities['HEM (Normal)'] || 0}%` }}></div>
                      </div>
                    </div>
                    <div className="prob-item">
                      <div className="prob-label">
                        <span>ALL (Cancer)</span>
                        <span>{result.probabilities['ALL (Cancer)'] || 0}%</span>
                      </div>
                      <div className="prob-bar">
                        <div className="prob-fill red" style={{ width: `${result.probabilities['ALL (Cancer)'] || 0}%` }}></div>
                      </div>
                    </div>
                  </div>
                )}

                <div className="disclaimer-banner">
                  {'\u26a0\ufe0f'} This result is for screening purposes only. Please consult a qualified hematologist for proper diagnosis and treatment.
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
